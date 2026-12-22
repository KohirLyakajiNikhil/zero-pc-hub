# __APP_TITLE__

Android app scaffolded on the Zero-PC hub VM.

- `app/src/main/java/__PACKAGE_DIR__/MainActivity.kt` — Jetpack Compose UI (edit this to build your app)
- `app/build.gradle.kts` — applicationId `__PACKAGE__`, versionCode / versionName, release signing from environment
- Release builds are produced **on the hub VM** (`build_project` tool / Build tab). The per-project release keystore lives outside git in `~/.android-keystores/`, and the signed `app-release.apk` is uploaded to this repo's `latest-dev` GitHub release.

## Updating the app

1. Edit files in this repo (`MainActivity.kt`, strings, resources, dependencies in `app/build.gradle.kts`).
2. Bump `versionCode` and `versionName` in `app/build.gradle.kts`.
3. Ask the hub agent to run `build_project`, or tap **Build** in the app's Build tab.
4. Open the APK download link on the phone — Android installs it over the previous version (same release key).
