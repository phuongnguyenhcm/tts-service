import asyncio
import threading
from collections.abc import AsyncGenerator, Callable, Iterator


async def iter_sync_in_thread(
    iter_factory: Callable[[threading.Event], Iterator[bytes]],
    *,
    maxsize=5,
    thread_name: str = "tts-sync-worker",
) -> AsyncGenerator[bytes, None]:
    if maxsize < 1:
        raise ValueError("maxsize must be at least 1")

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[bytes | Exception | None] = asyncio.Queue()
    stop_event = threading.Event()
    slots = threading.Semaphore(maxsize)

    def _push(item: bytes | Exception | None) -> None:
        # Nhờ luồng chính nhét thẳng vào queue (không bao giờ bị chặn)
        if not stop_event.is_set():
            try:
                loop.call_soon_threadsafe(queue.put_nowait, item)
            except RuntimeError:
                pass

    def _acquire_slot() -> bool:
        while not stop_event.is_set():
            if slots.acquire(timeout=0.05):
                return not stop_event.is_set()
        return False

    def _worker() -> None:
        it = None
        try:
            it = iter(iter_factory(stop_event)) 
            while not stop_event.is_set():
                if not _acquire_slot():
                    return
                try:
                    chunk = next(it)
                except StopIteration:
                    break

                if stop_event.is_set():
                    return
                
                if chunk:
                    _push(chunk)
                else:
                    slots.release()

        except Exception as exc:
            _push(exc)
        else:
            _push(None)
        finally:
            close = getattr(it, "close", None)
            if callable(close):
                close()

    worker = asyncio.create_task(asyncio.to_thread(_worker), name=thread_name)
    try:
        while True:
            item = await queue.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            slots.release() 
            yield item
    finally:
        stop_event.set()
        slots.release()    
        await asyncio.gather(worker, return_exceptions=True)
