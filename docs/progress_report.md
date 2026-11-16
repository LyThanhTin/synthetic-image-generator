# Assignment 2 Progress Report

## Objective
Build a configurable Modern OpenGL / GLSL synthetic image generator that exports RGB images and ground-truth labels for object detection, instance segmentation and depth estimation.

## Current progress
- Repository structure established.
- Graphics helper library copied for selective reuse.
- OBJ / PLY parser source copied for validation and adaptation.
- Sample OBJ / PLY assets included.
- Milestone 0 OpenGL integration remains to be executed and verified locally.

## Evidence to capture
- Screenshot of running 3D cube window.
- Terminal output showing OpenGL version and renderer.
- Successful OBJ and PLY loading results.

## Challenges / next actions
- Adapt loader APIs to the new package layout.
- Separate CPU mesh parsing from GPU resource creation.
- Implement and verify RGB, instance-ID and depth rendering passes.
