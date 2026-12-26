#!/usr/bin/env python3
"""
Web + visual LoRA trainer for the Jetson TX1 local agent.

Given a topic / search query, this module:
  1. Creates or selects a task weight index in weight_index.
  2. Fetches public web summaries (Wikipedia / DuckDuckGo) and builds text Q&A pairs.
  3. Optionally downloads public-domain / Wikimedia Commons labeled images to
     <INDEX_ROOT>/web_images/<slug>/ and encodes them into float32 visual embeddings
     using tx1-img-embed (mmproj) when available.
  4. Builds multimodal (image_emb, prompt, label) + text training pairs, logs them,
     and launches tx1-lora-train in the background (with graceful text-only fallback
     if mmproj or tx1-img-embed is unavailable).

Python 3.6 compatible. Stdlib only.
"""
import os
import re
import sys
import json
import html
import time
import tempfile
import threading
import subprocess
import urllib.request
import urllib.parse
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weight_index
import lora_trainer
import agent_router

USER_AGENT = "JetsonTX1LocalAgent/1.0 (https://github.com/MadRoboticist/embedded-agent-os)"
HTTP_TIMEOUT = 12


def _web_images_root():
    return os.path.join(weight_index.INDEX_ROOT, "web_images")


def _slugify(text):
    s = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "").strip().lower()).strip("_")
    return (s[:40] or "web_topic")


def _http_get(url, timeout=HTTP_TIMEOUT):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _strip_html(raw):
    if not raw:
        return ""
    s = re.sub(r"<script[^>]*>.*?</script>", " ", raw, flags=re.I | re.S)
    s = re.sub(r"<style[^>]*>.*?</style>", " ", s, flags=re.I | re.S)
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def web_search(query, max_results=4, timeout=HTTP_TIMEOUT):
    """Fetch concise public web summaries using Wikipedia API + DuckDuckGo HTML fallback.

    Returns list of dicts: [{"title": ..., "snippet": ..., "url": ...}].
    """
    q = (query or "").strip()
    if not q:
        return []
    results = []

    # 1. Wikipedia API (fast, clean, structured, no API key)
    try:
        params = urllib.parse.urlencode({
            "action": "query",
            "list": "search",
            "srsearch": q,
            "srlimit": str(max(1, min(6, int(max_results)))),
            "format": "json",
            "utf8": "1",
        })
        raw = _http_get("https://en.wikipedia.org/w/api.php?" + params, timeout=timeout)
        data = json.loads(raw.decode("utf-8", "replace"))
        hits = ((data.get("query") or {}).get("search") or [])
        titles = [h.get("title") for h in hits if h.get("title")]
        extracts = {}
        if titles:
            eparams = urllib.parse.urlencode({
                "action": "query",
                "prop": "extracts",
                "exintro": "1",
                "explaintext": "1",
                "exsentences": "3",
                "titles": "|".join(titles[:max_results]),
                "format": "json",
                "utf8": "1",
            })
            eraw = _http_get("https://en.wikipedia.org/w/api.php?" + eparams, timeout=timeout)
            edata = json.loads(eraw.decode("utf-8", "replace"))
            pages = ((edata.get("query") or {}).get("pages") or {})
            for page in pages.values():
                t = page.get("title")
                ex = (page.get("extract") or "").strip()
                if t and ex:
                    extracts[t] = ex[:600]
        for h in hits[:max_results]:
            title = h.get("title") or ""
            snippet = extracts.get(title) or _strip_html(h.get("snippet") or "")
            if not snippet:
                continue
            url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
            results.append({"title": title, "snippet": snippet, "url": url, "source": "wikipedia"})
    except Exception:
        pass

    # 2. DuckDuckGo HTML fallback if Wikipedia returned fewer than 2 hits
    if len(results) < 2:
        try:
            url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote_plus(q)
            raw = _http_get(url, timeout=timeout).decode("utf-8", "replace")
            blocks = re.findall(
                r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?<a[^>]*class="result__snippet"[^>]*>(.*?)</a>',
                raw, flags=re.I | re.S,
            )
            for href, title_html, snip_html in blocks[:max_results]:
                title = _strip_html(title_html)
                snippet = _strip_html(snip_html)
                if title and snippet:
                    results.append({"title": title, "snippet": snippet[:500], "url": href, "source": "duckduckgo"})
                    if len(results) >= max_results:
                        break
        except Exception:
            pass

    return results[:max_results]


def fetch_images(query, count=6, slug=None, timeout=HTTP_TIMEOUT):
    """Download public Wikimedia Commons labeled thumbnails for a search term.

    Saves JPEGs/PNGs under <INDEX_ROOT>/web_images/<slug>/ plus manifest.json.
    Returns dict: {"ok": bool, "dir": str, "images": [{"path", "title", "caption", "url"}], "error": str|None}
    """
    q = (query or "").strip()
    if not q:
        return {"ok": False, "dir": "", "images": [], "error": "empty query"}
    count = max(1, min(12, int(count or 6)))
    folder_slug = _slugify(slug or q)
    out_dir = os.path.join(_web_images_root(), folder_slug)
    os.makedirs(out_dir, exist_ok=True)

    params = urllib.parse.urlencode({
        "action": "query",
        "generator": "search",
        "gsrnamespace": "6",
        "gsrsearch": q,
        "gsrlimit": str(min(20, count * 3)),
        "prop": "imageinfo",
        "iiprop": "url|extmetadata|mime",
        "iiurlwidth": "384",
        "format": "json",
        "utf8": "1",
    })
    try:
        raw = _http_get("https://commons.wikimedia.org/w/api.php?" + params, timeout=timeout)
        data = json.loads(raw.decode("utf-8", "replace"))
    except Exception as e:
        return {"ok": False, "dir": out_dir, "images": [], "error": "Wikimedia Commons search failed: %s" % e}

    pages = ((data.get("query") or {}).get("pages") or {})
    downloaded = []
    idx = 0
    for page in pages.values():
        if len(downloaded) >= count:
            break
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        mime = (info.get("mime") or "").lower()
        if mime not in ("image/jpeg", "image/jpg", "image/png"):
            continue
        img_url = info.get("thumburl") or info.get("url") or ""
        if not img_url:
            continue
        ext = ".png" if "png" in mime else ".jpg"
        title = (page.get("title") or "").replace("File:", "").strip()
        meta = info.get("extmetadata") or {}
        desc_raw = ((meta.get("ImageDescription") or {}).get("value")
                    or (meta.get("ObjectName") or {}).get("value")
                    or title)
        caption = _strip_html(desc_raw)[:180]
        if not caption:
            caption = title[:120] or q

        idx += 1
        fname = "img_%02d%s" % (idx, ext)
        dest = os.path.join(out_dir, fname)
        try:
            img_bytes = _http_get(img_url, timeout=timeout)
            if len(img_bytes) < 512:
                continue
            with open(dest, "wb") as f:
                f.write(img_bytes)
            downloaded.append({
                "path": dest,
                "title": title,
                "caption": caption,
                "url": img_url,
                "query": q,
            })
        except Exception:
            continue

    manifest_path = os.path.join(out_dir, "manifest.json")
    try:
        with open(manifest_path, "w") as f:
            json.dump({"query": q, "slug": folder_slug, "images": downloaded}, f, indent=2)
    except Exception:
        pass

    return {
        "ok": len(downloaded) > 0,
        "dir": out_dir,
        "images": downloaded,
        "error": None if downloaded else "no downloadable JPEG/PNG images found on Wikimedia Commons",
    }


def encode_image_embedding(image_path, out_path=None, timeout=120, job=None):
    """Encode an image into raw float32 visual embeddings via tx1-img-embed.

    Returns {"ok": bool, "out": str, "n_tokens": int, "n_embd": int, "error": str|None}.
    """
    emb_bin = lora_trainer.img_embed_binary()
    if not emb_bin:
        return {"ok": False, "out": "", "error": "tx1-img-embed not installed"}
    base_model = lora_trainer.base_model_path()
    if not base_model:
        return {"ok": False, "out": "", "error": "base model GGUF not found"}
    mmproj = lora_trainer.mmproj_path()
    if not mmproj:
        return {"ok": False, "out": "", "error": "mmproj GGUF not found"}
    if not image_path or not os.path.isfile(image_path):
        return {"ok": False, "out": "", "error": "image not found"}
    if not out_path:
        out_path = os.path.splitext(image_path)[0] + ".emb.bin"
    threads = lora_trainer._env_int("AGENT_TRAIN_THREADS", 4)
    cmd = [
        emb_bin,
        "--model", base_model,
        "--mmproj", mmproj,
        "--image", image_path,
        "--out", out_path,
        "--threads", str(threads),
    ]
    lora_trainer.wait_for_motion(job)
    if lora_trainer.stop_requested(job):
        return {"ok": False, "canceled": True, "out": out_path, "error": "canceled"}
    proc = None
    # Files, not pipes: on Python 3.6 a second communicate() after a timeout fails with "Invalid file
    # object" if the encoder has closed its output but is still freeing memory.
    out_f, err_f = tempfile.TemporaryFile(), tempfile.TemporaryFile()
    try:
        proc = subprocess.Popen(cmd, stdout=out_f, stderr=err_f)
        lora_trainer.track_process(proc, "embed")
        deadline = time.time() + timeout
        while True:
            try:
                proc.wait(timeout=0.25)
                break
            except subprocess.TimeoutExpired:
                if lora_trainer.stop_requested(job):
                    proc.kill()
                    proc.wait()
                    return {"ok": False, "canceled": True, "out": out_path, "error": "canceled"}
                if time.time() > deadline:
                    proc.kill()
                    proc.wait()
                    return {"ok": False, "out": out_path, "error": "tx1-img-embed timed out after %ss" % timeout}
        out_f.seek(0)
        err_f.seek(0)
        proc.stdout_text = out_f.read().decode("utf-8", "replace")
        proc.stderr_text = err_f.read().decode("utf-8", "replace")
    except Exception as e:
        return {"ok": False, "out": out_path, "error": str(e)}
    finally:
        if proc is not None:
            lora_trainer.untrack_process(proc, "embed")
        out_f.close()
        err_f.close()
    if lora_trainer.stopped_for_motion(proc) and not lora_trainer.stop_requested(job):
        return encode_image_embedding(image_path=image_path, out_path=out_path, timeout=timeout, job=job)
    if proc.returncode != 0 or not os.path.isfile(out_path):
        return {"ok": False, "out": out_path, "error": (proc.stderr_text or "").strip()[-300:] or ("exit %s" % proc.returncode)}
    info = {"ok": True, "out": out_path, "error": None}
    for line in (proc.stdout_text or "").splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                parsed = json.loads(line)
                info.update(parsed)
            except ValueError:
                pass
    return info


_CAPTION_NOISE_RE = re.compile(
    r"(?:^file:|\b(?:img|dsc|dscn|pxl|dcim|mvimg|vid|screenshot)[\s_-]?\d+\b"
    r"|\bP\d{6,8}\b|\b\d{4}[-_.]\d{2}[-_.]\d{2}\b|\b(?:19|20)\d{6}\b"
    r"|\b\d{3,4}x\d{3,4}\b|\b\d+px\b|\.(?:jpe?g|png|webp|gif|svg|tiff?|bmp)\b)",
    re.I,
)

_NEGATIVE_DISTRACTORS = [
    "bicycle", "coffee mug", "laptop", "chair", "water bottle",
    "keyboard", "backpack", "scissors", "toaster", "umbrella",
]


def clean_web_caption(caption, topic=""):
    """Strip Wikimedia Commons filenames, dates, and camera metadata from a caption."""
    s = (caption or "").strip()
    s = _CAPTION_NOISE_RE.sub(" ", s)
    s = s.replace("_", " ")
    s = _CAPTION_NOISE_RE.sub(" ", s)
    s = re.sub(r"[\(\)\[\]]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" -,:;.")
    if len(s) < 3 or not re.search(r"[a-zA-Z]{2,}", s):
        return (topic or "").strip()
    return s[:140]


def _pick_distractor(topic, idx=0):
    low = (topic or "").strip().lower()
    choices = [d for d in _NEGATIVE_DISTRACTORS if d not in low and low not in d]
    if not choices:
        return "bicycle"
    return choices[idx % len(choices)]


def build_web_training_pairs(topic, search_results, encoded_images=None):
    """Turn web summaries and optional encoded images into concise training pairs.

    Prioritizes real camera-crop and web visual pairs (including balanced negative
    yes/no pairs) under the 16-pair cap so visual examples are never dropped in
    favor of text-only snippets.
    """
    topic = (topic or "").strip()
    visual_pairs = []
    text_pairs = []
    encoded_images = encoded_images or []

    # 1) Multimodal visual recognition pairs first (camera crops before web images)
    ordered_imgs = sorted(
        list(encoded_images),
        key=lambda im: 0 if (im or {}).get("source") == "camera_crop" else 1,
    )
    for idx_i, img in enumerate(ordered_imgs):
        emb = img.get("emb_path") or ""
        if not emb or not os.path.isfile(emb):
            continue
        is_cam = img.get("source") == "camera_crop"
        src = "camera_crop" if is_cam else "web_image"
        cap = clean_web_caption(img.get("caption") or topic, topic=topic)
        short_cap = (cap or topic)[:140]
        if is_cam or topic.lower() in short_cap.lower():
            desc = "This shows %s." % (short_cap.rstrip(".") if short_cap else topic)
        else:
            desc = "This is %s: %s." % (topic, short_cap.rstrip("."))
        visual_pairs.append({
            "prompt": "What do you see in this image?",
            "reply": desc,
            "image_emb": emb,
            "source": src,
        })
        visual_pairs.append({
            "prompt": "Is there a %s in this image?" % topic,
            "reply": "Yes, I see %s." % (short_cap.rstrip(".") if topic.lower() in short_cap.lower() else ("%s (%s)" % (topic, short_cap.rstrip(".")))),
            "image_emb": emb,
            "source": src,
        })
        # Balanced negative pair to prevent an always-"Yes" bias
        neg = _pick_distractor(topic, idx_i)
        visual_pairs.append({
            "prompt": "Is there a %s in this image?" % neg,
            "reply": "No, this shows %s, not a %s." % (topic, neg),
            "image_emb": emb,
            "source": src + "_neg",
        })

    # 2) Text knowledge pairs from search results (fill remaining slots)
    for res in (search_results or [])[:4]:
        title = (res.get("title") or topic).strip()
        snippet = (res.get("snippet") or "").strip()
        if not snippet:
            continue
        short = snippet[:280].strip()
        text_pairs.append({
            "prompt": "What is %s?" % title,
            "reply": short,
            "source": "web_search",
        })
        text_pairs.append({
            "prompt": "Tell me briefly about %s." % topic,
            "reply": short,
            "source": "web_search",
        })

    # Deduplicate while preserving visual-first priority
    out = []
    seen = set()
    for p in visual_pairs + text_pairs:
        k = (p["prompt"], p["reply"], p.get("image_emb", ""))
        if k in seen:
            continue
        seen.add(k)
        out.append(p)
        if len(out) >= 16:
            break
    return out


def ensure_topic_index(topic, include_images=True):
    """Create or reuse a weight index for the requested topic."""
    slug = _slugify(topic)
    existing = weight_index.get_index(slug)
    if existing is not None:
        return existing, False
    words = [w for w in re.split(r"[^a-zA-Z0-9]+", (topic or "").lower()) if len(w) >= 3]
    prompt = (
        "You are a specialist assistant on a Jetson TX1 trained on %s. "
        "Answer clearly in one to three short sentences." % topic
    )
    if include_images:
        prompt += " When looking at a camera image, identify %s accurately when present." % topic
    entry = weight_index.create_index(
        slug,
        description="Web-trained specialist index for %s." % topic,
        keywords=words or [slug],
        system_prompt=prompt,
        tools=["camera"] if include_images else [],
        auto_created=True,
        source_prompt="learn %s" % topic,
    )
    return entry, True


def _web_canceled(job, index_id):
    if isinstance(job, dict) and job.get("pause_requested") and not lora_trainer.job_canceled(job) \
            and not lora_trainer.shutdown_requested():
        return {"ok": False, "paused": True, "index": index_id, "error": "paused for Fix model"}
    err = "Web learning canceled"
    if job:
        lora_trainer.update_job(job, state="canceled", error="canceled", message=err)
    return {"ok": False, "canceled": True, "index": index_id, "error": err}


def _save_camera_crop(camera_jpeg, slug):
    """Save a TX1 camera JPEG crop under web_images/<slug>/ for visual grounding."""
    if not camera_jpeg or not isinstance(camera_jpeg, (bytes, bytearray)):
        return ""
    try:
        out_dir = os.path.join(_web_images_root(), _slugify(slug or "camera"))
        if not os.path.isdir(out_dir):
            os.makedirs(out_dir)
        out_path = os.path.join(out_dir, "camera_crop_%d.jpg" % int(time.time() * 1000))
        with open(out_path, "wb") as f:
            f.write(bytes(camera_jpeg))
        return out_path
    except (IOError, OSError):
        return ""


def run_web_learn(topic, query=None, include_images=True, image_count=6, job=None, hparams=None,
                  target_index=None, camera_jpeg=None, camera_image_path=None,
                  mark_idle_learned=False):
    """Full pipeline: index -> web search -> camera crop + image fetch -> mmproj embed -> LoRA train."""
    topic = (topic or "").strip()
    search_q = (query or topic).strip()
    if not topic:
        return {"ok": False, "error": "topic is required"}

    if target_index:
        existing = weight_index.get_index(target_index)
        if existing is not None:
            entry, created = existing, False
        else:
            entry, created = ensure_topic_index(topic, include_images=include_images)
    else:
        entry, created = ensure_topic_index(topic, include_images=include_images)
    index_id = entry["id"]

    if lora_trainer.job_canceled(job):
        return _web_canceled(job, index_id)
    if job:
        lora_trainer.update_job(job, state="running", index=index_id,
                                message="Searching the web for '%s'..." % search_q)
    search_results = web_search(search_q, max_results=4)
    if lora_trainer.stop_requested(job):
        return _web_canceled(job, index_id)

    encoded_images = []
    image_note = ""
    cam_path = camera_image_path if (camera_image_path and os.path.isfile(camera_image_path)) else ""
    if not cam_path and camera_jpeg:
        cam_path = _save_camera_crop(camera_jpeg, _slugify(topic))
    if include_images and cam_path and lora_trainer.img_embed_binary() and lora_trainer.mmproj_path():
        if job:
            lora_trainer.update_job(job, message="Encoding TX1 camera crop for '%s' with mmproj..." % topic)
        cer = encode_image_embedding(cam_path, job=job)
        if lora_trainer.stop_requested(job) or cer.get("canceled"):
            return _web_canceled(job, index_id)
        if cer.get("ok") and cer.get("out"):
            encoded_images.append({
                "path": cam_path,
                "caption": topic,
                "emb_path": cer["out"],
                "n_tokens": cer.get("n_tokens"),
                "source": "camera_crop",
            })
    if include_images:
        if job:
            lora_trainer.update_job(job, message="Fetching labeled images for '%s' from Wikimedia Commons..." % search_q)
        img_res = fetch_images(search_q, count=image_count, slug=index_id)
        if lora_trainer.stop_requested(job):
            return _web_canceled(job, index_id)
        imgs = img_res.get("images") or []
        if imgs:
            if lora_trainer.img_embed_binary() and lora_trainer.mmproj_path():
                if job:
                    lora_trainer.update_job(job, message="Encoding %d images with mmproj..." % len(imgs))
                for idx_i, im in enumerate(imgs):
                    if lora_trainer.stop_requested(job):
                        return _web_canceled(job, index_id)
                    if job:
                        lora_trainer.update_job(
                            job,
                            message="Encoding image %d/%d with mmproj..." % (idx_i + 1, len(imgs)),
                        )
                    er = encode_image_embedding(im["path"], job=job)
                    if lora_trainer.stop_requested(job) or er.get("canceled"):
                        return _web_canceled(job, index_id)
                    if er.get("ok") and er.get("out"):
                        item = dict(im)
                        item["emb_path"] = er["out"]
                        item["n_tokens"] = er.get("n_tokens")
                        encoded_images.append(item)
                if not encoded_images:
                    image_note = "Image encoding failed; falling back to text-only training."
            else:
                image_note = "tx1-img-embed or mmproj not found; using text-only web training."
        else:
            image_note = img_res.get("error") or "No web images found; using text-only web training."

    pairs = build_web_training_pairs(topic, search_results, encoded_images=encoded_images)
    if not pairs:
        err = "Could not gather any web text or images for '%s'." % search_q
        if job:
            lora_trainer.update_job(job, state="failed", error=err, message=err)
        return {"ok": False, "index": index_id, "error": err}

    for p in pairs:
        rec = {
            "type": "web_learn_example",
            "topic": topic,
            "prompt": p["prompt"],
            "ideal_reply": p["reply"],
            "source": p.get("source") or "web_learn",
        }
        if p.get("image_emb"):
            rec["image_emb"] = p["image_emb"]
        weight_index.log_example(index_id, rec)

    if job:
        lora_trainer.update_job(
            job,
            message="Collected %d pairs (%d visual). Starting LoRA training for '%s'..." % (
                len(pairs), len(encoded_images), index_id),
        )

    if lora_trainer.stop_requested(job):
        return _web_canceled(job, index_id)
    tr = lora_trainer.run_training(index_id, pairs=pairs, hparams=hparams, job=job, reason="web_learn")
    tr["topic"] = topic
    tr["query"] = search_q
    tr["index"] = index_id
    tr["created_index"] = created
    tr["web_hits"] = len(search_results)
    tr["images_encoded"] = len(encoded_images)
    if image_note:
        tr["image_note"] = image_note
    if mark_idle_learned and tr.get("ok"):
        record_idle_learned(topic)
    if job:
        if tr.get("ok"):
            lora_trainer.update_job(
                job,
                state="done",
                result=tr,
                message="Learned '%s' into index '%s' (%d pairs, %d visual). LoRA active." % (
                    topic, index_id, len(pairs), len(encoded_images)),
            )
        elif tr.get("paused"):
            pass  # scheduler re-queues this web_learn job for resume
        else:
            lora_trainer.update_job(
                job,
                state="failed",
                result=tr,
                error=tr.get("error"),
                message="Web training failed: %s" % (tr.get("error") or "unknown error"),
            )
    return tr



def resolve_idle_camera_target_index(topic):
    """Pick where idle camera learning trains.

    Ask the router whether the topic belongs to an existing specialized index
    (not general / vision_scene / vision_overlay / router). Otherwise fall back to
    vision_scene so idle learning never creates single-object silos.
    """
    fallback = "vision_scene" if weight_index.get_index("vision_scene") is not None else None
    topic = (topic or "").strip()
    if not topic:
        return fallback
    try:
        import agent_router
        decision = agent_router.route("what do you know about %s that the camera sees?" % topic)
    except Exception:
        return fallback
    if not isinstance(decision, dict):
        return fallback
    idx = decision.get("index")
    if not idx or idx in ("router", "driving", "general", "vision_scene", "vision_overlay"):
        return fallback
    entry = weight_index.get_index(idx)
    if entry is None:
        return fallback
    idx = entry.get("id")
    try:
        import agent_router
        agent_router.record_routing_example(
            "what do you know about %s that the camera sees?" % topic, idx, True,
            source="route:idle_camera")
    except Exception:
        pass
    return idx

def start_web_learn_job(topic, query=None, include_images=True, image_count=6, hparams=None,
                        source="directed", target_index=None, camera_jpeg=None,
                        camera_image_path=None):
    """Launch run_web_learn in a background thread and return job info immediately."""
    topic = (topic or "").strip()
    if not topic:
        return {"ok": False, "error": "topic is required"}
    if lora_trainer.shutdown_requested():
        return {"ok": False, "error": "agent is shutting down"}
    source = "idle_camera" if source == "idle_camera" else "directed"
    # Consolidate idle camera visual learning into vision_scene so overnight
    # learning actually improves live scene answers instead of dead-end silos.
    if target_index is None and source == "idle_camera":
        target_index = resolve_idle_camera_target_index(topic)
    if target_index and weight_index.get_index(target_index) is not None:
        entry, created = weight_index.get_index(target_index), False
    else:
        entry, created = ensure_topic_index(topic, include_images=include_images)
    index_id = entry["id"]

    cam_path = camera_image_path if (camera_image_path and os.path.isfile(camera_image_path)) else ""
    if not cam_path and camera_jpeg:
        cam_path = _save_camera_crop(camera_jpeg, _slugify(topic))

    def _worker(job):
        try:
            run_web_learn(topic, query=query, include_images=include_images,
                          image_count=image_count, job=job, hparams=hparams,
                          target_index=index_id, camera_image_path=cam_path or None,
                          mark_idle_learned=(source == "idle_camera"))
        except Exception as e:
            lora_trainer.update_job(job, state="failed", error=str(e),
                                    message="Web learning crashed: %s" % e)

    job, queued, pos = lora_trainer.submit_job(index_id, "web_learn", _worker, source=source)
    # Keep enough info on the job to rebuild it after a restart.
    try:
        with lora_trainer.TRAIN_LOCK:
            job["topic"] = topic
            job["query"] = (query or topic).strip()
            job["include_images"] = bool(include_images)
            job["image_count"] = int(image_count or 6)
            job["target_index"] = index_id
            if cam_path:
                job["camera_image_path"] = cam_path
            if isinstance(hparams, dict):
                job["hparams"] = dict(hparams)
        lora_trainer.save_queue()
    except Exception:
        pass
    return {
        "ok": True,
        "job_id": job["job_id"],
        "queued": bool(queued),
        "queue_position": pos,
        "index": index_id,
        "created_index": created,
        "topic": topic,
        "query": (query or topic).strip(),
        "include_images": bool(include_images),
        "source": source,
        "priority_level": job.get("priority_level"),
    }


# ------------------------------------------------------------------ idle camera curiosity

IDLE_GENERIC_WORDS = set([
    "room", "rooms", "wall", "walls", "background", "image", "images", "person", "people",
    "none", "nothing", "object", "objects", "thing", "things", "floor", "ceiling", "scene",
    "photo", "picture", "camera", "view", "area", "space", "item", "items", "stuff",
    "something", "unknown", "unclear", "n/a", "no objects", "indoor", "indoors", "interior",
    "the", "a", "an", "and", "or", "some", "various", "several", "there", "is", "are",
    "visible", "seen", "light", "shadow", "corner", "side", "front", "back", "left", "right",
])

IDLE_LEARNED_WINDOW_S = 24 * 3600


def idle_learned_path():
    root = os.path.expanduser(os.environ.get("AGENT_WEIGHTS_ROOT", weight_index.INDEX_ROOT))
    return os.path.join(root, "idle_learned.json")


def load_idle_learned():
    try:
        with open(idle_learned_path()) as f:
            data = json.load(f)
    except (IOError, OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    out = {}
    for k, v in data.items():
        try:
            out[str(k)] = float(v)
        except (TypeError, ValueError):
            pass
    return out


def record_idle_learned(topic, ts=None):
    topic = _normalize_topic(topic)
    if not topic:
        return
    data = load_idle_learned()
    data[topic] = float(ts if ts is not None else time.time())
    # Drop entries older than 7 days to keep the file small.
    cutoff = time.time() - 7 * 24 * 3600
    data = dict((k, v) for k, v in data.items() if v >= cutoff)
    path = idle_learned_path()
    try:
        d = os.path.dirname(path)
        if d and not os.path.isdir(d):
            os.makedirs(d)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2, sort_keys=True)
        os.replace(tmp, path)
    except (IOError, OSError):
        pass


def _normalize_topic(raw):
    t = (raw or "").strip().lower()
    t = re.sub(r"^[\s\-*\d.)\"'\[\]#:]+", "", t)
    t = re.sub(r"[.!?;:\"'\[\]()]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip(" -,")
    t = re.sub(r"^(?:a|an|the|some|one|two|three)\s+", "", t)
    return t.strip()


def parse_camera_topics(text):
    """Turn the local VLM's comma-separated object list into clean topic strings."""
    text = (text or "").strip()
    if not text:
        return []
    # Drop a leading sentence like "I see:" and keep the list.
    text = re.sub(r"^.*?:\s*", "", text) if ":" in text[:40] else text
    parts = re.split(r"[,;\n]|\band\b", text)
    out = []
    for p in parts:
        t = _normalize_topic(p)
        if not t or len(t) < 3 or len(t) > 60:
            continue
        if t in IDLE_GENERIC_WORDS:
            continue
        words = [w for w in t.split() if w not in ("a", "an", "the")]
        if words and all(w in IDLE_GENERIC_WORDS for w in words):
            continue
        if not re.search(r"[a-z]", t):
            continue
        if len(words) > 5:
            continue
        if t not in out:
            out.append(t)
    return out[:3]


def pick_idle_topic(candidates, now=None, window_s=IDLE_LEARNED_WINDOW_S, learned=None):
    """Pick the first candidate not learned in the last window.

    If every visible topic was already covered recently, returns None (skip)
    rather than re-learning the same thing.
    """
    now = time.time() if now is None else now
    learned = load_idle_learned() if learned is None else learned
    for c in candidates or []:
        ts = learned.get(c)
        if ts is None or (now - float(ts)) >= window_s:
            return c
    return None


CAMERA_TOPIC_PROMPT = (
    "List 1 to 3 concrete physical objects you can see in this camera image. "
    "Reply with only a comma-separated list of short object names, nothing else."
)


def _base_lora_request():
    """Return a LoRA payload that zeroes all adapter scales (clean base weights)."""
    try:
        req, _ = weight_index.lora_request_for(None)
        return req
    except Exception:
        return None


def describe_camera_objects(image_jpeg, timeout=90):
    """Ask ONLY the local llama-server (SmolVLM) what objects are in the frame.

    Uses base weights (LoRA scales 0) so helper calls never inherit whatever
    topic adapter ran last. Never calls Grok/Claude/OpenAI or any external API.
    """
    if not image_jpeg:
        return ""
    content = [
        {"type": "image_url", "image_url": {"url": agent_router._image_data_uri(image_jpeg)}},
        {"type": "text", "text": CAMERA_TOPIC_PROMPT},
    ]
    messages = [
        {"role": "system", "content": "You name objects visible in images. Answer briefly."},
        {"role": "user", "content": content},
    ]
    return agent_router.llama_chat(messages, lora=_base_lora_request(), max_tokens=24, temperature=0.2, timeout=timeout)


# ------------------------------------------------------------------ zoom-in local retry

# Vague / generic answers that mean the wide-frame look did not identify a
# specific object, so a zoomed-in local retry is worth trying.
IDLE_VAGUE_WORDS = set([
    "table", "tables", "surface", "surfaces", "blurry", "blur", "desk", "counter",
    "unknown object", "some object", "an object", "not sure", "unsure", "cannot tell",
    "can't tell", "hard to tell", "too small", "furniture", "indoors room",
])

LOCATE_OBJECT_PROMPT = (
    "Give the bounding box of the main or most unfamiliar object in this camera image. "
    "Reply with only draw_box(x, y, w, h) where x, y is the top-left corner and "
    "x, y, w, h are percentages from 0 to 100. If no clear object is visible, reply none()."
)

ZOOM_NAME_PROMPT = (
    "This is a zoomed-in close-up of one object. Name the exact object in 1 to 4 words."
)


def is_vague_topic(topic):
    t = _normalize_topic(topic)
    if not t:
        return True
    if t in IDLE_GENERIC_WORDS or t in IDLE_VAGUE_WORDS:
        return True
    words = [w for w in t.split() if w not in ("a", "an", "the")]
    return bool(words) and all(w in IDLE_GENERIC_WORDS or w in IDLE_VAGUE_WORDS for w in words)


def _local_image_question(image_jpeg, prompt, max_tokens=32, timeout=90):
    """Ask ONLY the local llama-server (SmolVLM) on base weights. Never calls a cloud API."""
    if not image_jpeg:
        return ""
    content = [
        {"type": "image_url", "image_url": {"url": agent_router._image_data_uri(image_jpeg)}},
        {"type": "text", "text": prompt},
    ]
    messages = [
        {"role": "system", "content": "You look closely at images. Answer briefly."},
        {"role": "user", "content": content},
    ]
    return agent_router.llama_chat(messages, lora=_base_lora_request(), max_tokens=max_tokens, temperature=0.2, timeout=timeout)


def locate_camera_object(image_jpeg, timeout=90):
    """Ask the local SmolVLM for the box of the main/unfamiliar object (raw text)."""
    return _local_image_question(image_jpeg, LOCATE_OBJECT_PROMPT, max_tokens=32, timeout=timeout)


def describe_zoomed_crop(image_jpeg, timeout=90, question=None):
    """Ask the local SmolVLM to name the object in a zoomed-in crop."""
    prompt = ZOOM_NAME_PROMPT
    if question:
        prompt = ("This is a zoomed-in close-up of part of the camera view. "
                  "Look closely and answer the user's question in one or two short sentences. "
                  "User's question: %s" % str(question).strip()[:300])
    return _local_image_question(image_jpeg, prompt, max_tokens=24 if not question else 90, timeout=timeout)
