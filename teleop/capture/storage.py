"""Bounded asynchronous local recording; never flush/encode on the control loop."""
from __future__ import annotations

import json
from pathlib import Path
import queue
import threading

from PIL import Image

from control.safety import SafetyError


class SessionWriter:
    def __init__(self, root, metadata, queue_size=128):
        self.root=Path(root)
        self.root.mkdir(parents=True,exist_ok=False)
        (self.root/'session.json').write_text(json.dumps(metadata,indent=2)+'\n')
        self.queue=queue.Queue(maxsize=queue_size)
        self.error=None
        self.active=None
        self.episodes=0
        self.samples=0
        self.closed=False
        self.thread=threading.Thread(target=self._worker,name='capture-disk-writer',daemon=True)
        self.thread.start()

    def check(self):
        if self.error is not None:raise SafetyError(f'Recording failed: {self.error}')

    def _enqueue(self,item):
        self.check()
        try:self.queue.put_nowait(item)
        except queue.Full as exc:
            raise SafetyError('Capture disk queue full; stopping rather than dropping frames') from exc

    def begin(self, task, started):
        if self.active is not None:raise SafetyError('An episode is already recording')
        number=self.episodes;self.episodes+=1;self.samples=0
        path=self.root/f'episode_{number:06d}'
        self.active={'id':number,'task':task,'started_monotonic_s':started,'path':path}
        self._enqueue(('begin',dict(self.active)))
        return number

    def append(self,row,rgb=None):
        if self.active is None:return
        row=dict(row,episode_id=self.active['id'],frame_index=self.samples,
                 task=self.active['task'])
        if rgb is not None:
            row['rgb']=f'rgb/{self.samples:06d}.jpg'
            rgb=rgb.copy()
        self._enqueue(('frame',(self.active['path'],row,rgb)))
        self.samples+=1

    def end(self,status='COMPLETE'):
        if self.active is None:return
        meta={**self.active,'status':status,'sample_count':self.samples}
        self._enqueue(('end',meta))
        self.active=None
        return meta

    def _worker(self):
        stream=None
        try:
            while True:
                item=self.queue.get()
                try:
                    if item is None:break
                    kind,data=item
                    if kind=='begin':
                        path=data['path'];path.mkdir()
                        (path/'rgb').mkdir()
                        stream=(path/'samples.jsonl').open('x')
                    elif kind=='frame':
                        path,row,rgb=data
                        if rgb is not None:Image.fromarray(rgb).save(path/row['rgb'],quality=95)
                        stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
                    elif kind=='end':
                        stream.close();stream=None
                        path=data.pop('path')
                        (path/'episode.json').write_text(json.dumps(data,indent=2)+'\n')
                finally:self.queue.task_done()
        except BaseException as exc:
            self.error=repr(exc)
        finally:
            if stream is not None:stream.close()

    def close(self):
        if self.closed:return
        if self.active is not None:self.end('INTERRUPTED')
        # Hardware is already OFF before this potentially slow drain.
        while self.thread.is_alive():
            self.check()
            try:self.queue.put(None,timeout=.1);break
            except queue.Full:continue
        self.thread.join(timeout=30)
        if self.thread.is_alive():raise SafetyError('Disk writer did not stop; source rows preserved, not certified complete')
        self.closed=True
        self.check()
