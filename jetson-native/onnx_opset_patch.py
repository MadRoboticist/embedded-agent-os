#!/usr/bin/env python3
"""Rewrite an ONNX file's default-domain opset and drop Reshape 'allowzero' attrs.

Pure Python 3.6 stdlib protobuf walk, so the TX1 does not need the onnx package.
Used to turn the YOLOv5n v6.0 export (opset 14, FP32) into an opset 13 graph
that the TensorRT 8.2 ONNX parser accepts. Only safe when every allowzero is 0.
"""
import sys


def read_varint(buf, pos):
    shift = 0
    result = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7


def write_varint(value):
    out = bytearray()
    while True:
        b = value & 0x7F
        value >>= 7
        if value:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def parse_fields(buf):
    """Return list of (field_number, wire_type, payload_bytes_or_int)."""
    fields = []
    pos = 0
    n = len(buf)
    while pos < n:
        key, pos = read_varint(buf, pos)
        field = key >> 3
        wt = key & 7
        if wt == 0:
            val, pos = read_varint(buf, pos)
            fields.append((field, wt, val))
        elif wt == 1:
            fields.append((field, wt, buf[pos:pos + 8]))
            pos += 8
        elif wt == 2:
            ln, pos = read_varint(buf, pos)
            fields.append((field, wt, buf[pos:pos + ln]))
            pos += ln
        elif wt == 5:
            fields.append((field, wt, buf[pos:pos + 4]))
            pos += 4
        else:
            raise ValueError("unsupported wire type %d" % wt)
    return fields


def encode_fields(fields):
    out = bytearray()
    for field, wt, val in fields:
        out += write_varint((field << 3) | wt)
        if wt == 0:
            out += write_varint(val)
        elif wt == 2:
            out += write_varint(len(val))
            out += val
        else:
            out += val
    return bytes(out)


def attr_name(attr_bytes):
    for field, wt, val in parse_fields(attr_bytes):
        if field == 1 and wt == 2:
            return val.decode("utf-8", "replace")
    return ""


def attr_int(attr_bytes):
    # AttributeProto.i is field 3, varint. Absent means 0.
    for field, wt, val in parse_fields(attr_bytes):
        if field == 3 and wt == 0:
            return val
    return 0


def patch_node(node_bytes, stats):
    fields = parse_fields(node_bytes)
    op_type = ""
    for field, wt, val in fields:
        if field == 4 and wt == 2:
            op_type = val.decode("utf-8", "replace")
    out = []
    for field, wt, val in fields:
        if field == 5 and wt == 2 and op_type == "Reshape" and attr_name(val) == "allowzero":
            if attr_int(val) != 0:
                raise SystemExit("Reshape allowzero=1 found; cannot safely drop it")
            stats["allowzero_dropped"] += 1
            continue
        # Recurse into subgraphs (AttributeProto.g = 6, graphs = 11) just in case.
        if field == 5 and wt == 2:
            val = patch_attribute(val, stats)
        out.append((field, wt, val))
    return encode_fields(out)


def patch_attribute(attr_bytes, stats):
    fields = parse_fields(attr_bytes)
    out = []
    for field, wt, val in fields:
        if field == 6 and wt == 2:
            val = patch_graph(val, stats)
        elif field == 11 and wt == 2:
            val = patch_graph(val, stats)
        out.append((field, wt, val))
    return encode_fields(out)


def patch_graph(graph_bytes, stats):
    out = []
    for field, wt, val in parse_fields(graph_bytes):
        if field == 1 and wt == 2:
            val = patch_node(val, stats)
        out.append((field, wt, val))
    return encode_fields(out)


def patch_opset(opset_bytes, target, stats):
    fields = parse_fields(opset_bytes)
    domain = ""
    for field, wt, val in fields:
        if field == 1 and wt == 2:
            domain = val.decode("utf-8", "replace")
    out = []
    for field, wt, val in fields:
        if field == 2 and wt == 0 and domain in ("", "ai.onnx"):
            stats["opset_before"] = val
            val = target
        out.append((field, wt, val))
    return encode_fields(out)


def main():
    if len(sys.argv) != 4:
        print("usage: onnx_opset_patch.py IN.onnx OUT.onnx TARGET_OPSET")
        return 2
    src, dst, target = sys.argv[1], sys.argv[2], int(sys.argv[3])
    with open(src, "rb") as f:
        data = f.read()
    stats = {"allowzero_dropped": 0, "opset_before": None}
    out = []
    for field, wt, val in parse_fields(data):
        if field == 7 and wt == 2:
            val = patch_graph(val, stats)
        elif field == 8 and wt == 2:
            val = patch_opset(val, target, stats)
        out.append((field, wt, val))
    with open(dst, "wb") as f:
        f.write(encode_fields(out))
    print("opset %s -> %d, dropped %d Reshape allowzero attrs, wrote %s" % (
        stats["opset_before"], target, stats["allowzero_dropped"], dst))
    return 0


if __name__ == "__main__":
    sys.exit(main())
