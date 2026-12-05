from launcher.exec import cargo_build
if not cargo_build("release",False):
    raise SystemExit(1)
