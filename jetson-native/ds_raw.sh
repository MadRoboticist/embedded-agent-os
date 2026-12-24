#!/bin/bash
APP=/opt/nvidia/deepstream/deepstream-6.0/sources/apps/sample_apps/deepstream-test1/deepstream-test1-app
CONFIG=/opt/nvidia/deepstream/deepstream-6.0/sources/apps/sample_apps/deepstream-test1/dstest1_config.yml
echo "Running $APP for 6 seconds..."
timeout 6 $APP $CONFIG 2>&1 | head -80
echo "--- done ---"
