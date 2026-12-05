from wave import D,runtime_for,_build_subprocess_env,spawn_when_available
r=runtime_for('virtual');folder=D/'ideal_reference';env=_build_subprocess_env()
env.update(SERVINGSTUDIO_NO_GPU='1',VIBESIM_COLLECT_EXPORT=str(folder/'missing.json'),PYTHONPATH=str(r)+':'+env['PYTHONPATH'])
with (folder/'export.log').open('w') as f:
    spawn_when_available([r/'target/release/simulator','timing-predict',folder/'native.json'],f,env,r).wait()
