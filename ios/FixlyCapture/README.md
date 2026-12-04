# iOS capture component

`DepthCapture.swift` is source code to add to an Xcode iOS app. It detects and enables ARKit scene depth on supported iPhones/iPads, while allowing RGB capture on other devices.

This repository cannot build or sign an iPhone app from Windows. Create an Xcode project on a Mac, add this file, add camera permissions, and implement an authenticated upload client that sends RGB frames, camera intrinsics, transforms, and optional depth frames to the backend. Never label RGB-only captures as LiDAR/depth captures.
