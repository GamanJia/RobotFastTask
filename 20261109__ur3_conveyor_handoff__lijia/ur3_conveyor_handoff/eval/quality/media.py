"""Software video decoding without writing into the source dataset."""
from pathlib import Path


def inspect_video(path, store, mode='full', expected_frames=None, expected_shape=None, fps=30, preview=None, preview_frames=None):
    import av
    path=store.add(path)
    count=0;previous=None;first_time=None;last_time=None;first=None;last=None
    with av.open(str(path),mode='r') as container:
        stream=container.streams.video[0]
        stream.codec_context.thread_count=1
        rate=float(stream.average_rate) if stream.average_rate else None
        shape=[stream.height,stream.width,3]
        if rate is None or abs(rate-fps)>1e-3:raise ValueError('VIDEO_FPS_MISMATCH: '+str(path))
        if expected_shape and shape!=list(expected_shape):raise ValueError('VIDEO_SHAPE_MISMATCH: '+str(path))
        header_frames=int(stream.frames)
        if mode=='full':
            for frame in container.decode(stream):
                if frame.time is None:raise ValueError('VIDEO_MISSING_TIMESTAMP: '+str(path))
                t=float(frame.time)
                if previous is not None and (t<=previous or abs(t-previous-1/fps)>1e-3):
                    raise ValueError('VIDEO_TIMESTAMP_DISCONTINUITY: '+str(path))
                if frame.width!=shape[1] or frame.height!=shape[0]:raise ValueError('VIDEO_DYNAMIC_SHAPE')
                previous=t;last_time=t;count+=1
                if first_time is None:first_time=t
                if preview:
                    if first is None and (preview_frames is None or count-1==preview_frames[0]):
                        first=frame.reformat(width=320,height=240,format='rgb24').to_image()
                    if preview_frames is None or count-1==preview_frames[1]:last=frame
            if count==0:raise ValueError('EMPTY_VIDEO: '+str(path))
            if expected_frames is not None and count!=expected_frames:
                raise ValueError(f'VIDEO_FRAME_COUNT_MISMATCH: {path}, {count} != {expected_frames}')
            if preview:
                if first is None or last is None:raise ValueError('PREVIEW_FRAME_RANGE_OUTSIDE_VIDEO')
                base=Path(preview);base.parent.mkdir(parents=True,exist_ok=True)
                first.save(str(base)+'_first.jpg',quality=85)
                last.reformat(width=320,height=240,format='rgb24').to_image().save(str(base)+'_last.jpg',quality=85)
        elif mode=='header':
            if expected_frames is not None and header_frames and header_frames!=expected_frames:
                raise ValueError('VIDEO_HEADER_FRAME_COUNT_MISMATCH: '+str(path))
        else:raise ValueError('Unknown video inspection mode')
    return {'path':str(path),'mode':mode,'decoded_frames':count if mode=='full' else None,
            'header_frames':header_frames,'fps':rate,'shape':shape,'first_pts_s':first_time,'last_pts_s':last_time,
            'decode_verified':mode=='full','preview_prefix':str(preview) if preview and mode=='full' else None,
            'preview_frame_range':list(preview_frames) if preview and preview_frames is not None else None}
