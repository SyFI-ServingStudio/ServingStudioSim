"""Sample ideal TraceLab concurrency between stable light traffic and the highest observed loads."""
from ideal import preset,rolling
if __name__=='__main__':
    rolling([preset('v31',c) for c in (384,448,512,576,1024,1152,1664,2048,3072,5120,7200,8723)])
