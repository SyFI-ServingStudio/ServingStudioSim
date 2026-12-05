"""Cold same-input comparison of all three registered decode schedules."""

import json

from paired_stream import checked_rows, cold
from work import DECODE_TARGETS, STREAM_DECODE_TARGETS

from profiling.runners.attention.block_indexer_native import PreparedIndexer
from profiling.runners.attention.block_indexer_stream import PreparedStreamIndexer
from profiling.runners.attention.fused_block_indexer_decode import operands

if __name__ == "__main__":
    for b, c in dict.fromkeys((*DECODE_TARGETS, *STREAM_DECODE_TARGETS)):
        data = operands(b, c, 9)
        result = dict(batch=b, context=c, rows=9)
        for backend, mode in (
            ("split_context", "split"),
            ("cooperative_grid", "cooperative"),
            ("persistent_tiles", None),
        ):
            run = PreparedIndexer(*data, c, mode=mode) if mode else PreparedStreamIndexer(*data, c)
            run()
            checked_rows(data)
            result[backend] = cold(run)
        print(json.dumps(result), flush=True)
