# Android capture component

`AndroidScanCapture.kt` is Kotlin source to add to an Android Studio project using Google ARCore.

- Standard Android phones use RGB capture and the backend's calibrated multi-view workflow.
- ARCore devices that support `AUTOMATIC` depth use it as an enhanced input; the code explicitly records whether depth was available.
- Add the `com.google.ar:core` dependency to the host Android app and request camera permission at runtime.

This component does not claim that every Android phone has depth hardware. The mobile app must upload actual captured RGB frames and camera metadata after getting informed user consent.
