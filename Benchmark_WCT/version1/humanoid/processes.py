"""Work in several processes that ends when one of them is killed (out of memory, or a machine that limits long or busy processes).

A multiprocessing.Pool puts a new process in the place of the killed one, but the job it was at is lost, and the pool waits for it for
ever.  Here `each` is for games, which are expensive and stand for themselves: only the killed one is lost.  `pool` is for measurements,
which are worth nothing with a part missing: it gives up with a BrokenProcessPool.
"""
import concurrent.futures
import multiprocessing
import signal

LOST = ("not finished: the process of this game was killed or crashed (out of memory, or a limit of this machine on long or busy "
        "processes?)")


def each(function, jobs, workers, lost, ordered=True):
    """Yield function(job) for every job, `workers` at a time and each in a new process, in the order of the jobs or (ordered=False) as
    they are done; and lost(job) for one whose process was killed."""
    def apart(job):
        with pool(1) as one:
            try:
                return one.submit(function, job).result()
            except concurrent.futures.process.BrokenProcessPool:
                return lost(job)

    with concurrent.futures.ThreadPoolExecutor(max(1, min(workers, len(jobs)))) as threads:
        futures = [threads.submit(apart, job) for job in jobs]
        try:
            for future in futures if ordered else concurrent.futures.as_completed(futures):
                yield future.result()
        finally:
            for future in futures:                            # after Ctrl-C no new game begins
                future.cancel()


def pool(workers, start=None, args=()):
    """An executor of `workers` processes that each begin with start(*args)."""
    return concurrent.futures.ProcessPoolExecutor(workers, multiprocessing.get_context("spawn"), _begin, (start, args))


def _begin(start, args):
    signal.signal(signal.SIGINT, signal.SIG_DFL)              # Ctrl-C ends a process at once, and not after the jobs that wait for it
    if start:
        start(*args)
