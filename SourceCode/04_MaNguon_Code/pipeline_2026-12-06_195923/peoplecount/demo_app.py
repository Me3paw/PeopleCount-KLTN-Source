"""A14 Gradio interface over the demo command (FR-017, FR-019; the protocol's application plan).

Local only (127.0.0.1, no share link): the user picks a local video, a preset (RT or Acc) and a
finite line, either a locked line file or two end points with the inside side, previews the
line on the first frame, then runs the frozen preset. The result is the annotated H.264 MP4 and
the counts (IN, OUT, net flow, estimated inside, processing FPS). Estimated inside is demo-only
and unvalidated (DEC-046).
Run: python -m peoplecount.demo_app [--port 7860]
"""
import argparse
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from . import demo, io
from .demo_display import Display

DEFAULT_LINE = io.CAMERA1_LINE


def line_file(line_json, x1, y1, x2, y2, inside, width, height, folder):
    """A line file: the uploaded one, or one built from two end points (pixels) and the inside side."""
    if line_json:
        return Path(line_json)
    a, b = (float(x1), float(y1)), (float(x2), float(y2))
    if np.hypot(b[0] - a[0], b[1] - a[1]) < 1:
        raise ValueError('the two end points are the same point')
    rec = {'line_id': 'main', 'width': width, 'height': height, 'line_pixels': [list(a), list(b)],
           'line_normalized': [[a[0] / width, a[1] / height], [b[0] / width, b[1] / height]],
           'finite_segment': True, 'in_side_sign': 0}
    # inside side: "left" or "right" of the direction A -> B, as q's sign (protocol, Events)
    rec['in_side_sign'] = 1 if inside == 'left of A→B' else -1
    p = Path(folder) / 'line.json'
    p.write_text(json.dumps(rec))
    return p


def first_frame(video_path):
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise ValueError('the video cannot be read')
    return img


def preview(video, line_json, x1, y1, x2, y2, inside):
    img = first_frame(video)
    h, w = img.shape[:2]
    with tempfile.TemporaryDirectory() as d:
        (line,) = io.load_lines(line_file(line_json, x1, y1, x2, y2, inside, w, h, d), w, h, 'demo')
    display = Display(w, h)
    canvas = display.frame(img)
    display.text(canvas, 'Line preview', 25, 36, 0.92, thickness=2)
    display.text(canvas, 'First source frame', 25, 69)
    display.line(canvas, line)
    return canvas[:, :, ::-1]


def run(video, preset, line_json, x1, y1, x2, y2, inside, device):
    img = first_frame(video)
    h, w = img.shape[:2]
    base = io.ROOT / 'temp' / 'demo_app'
    base.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=time.strftime('%Y-%m-%d_%H%M%S_'), dir=base))
    lf = line_file(line_json, x1, y1, x2, y2, inside, w, h, out)
    folder, counts = demo.run(video, lf, preset, out / preset, 'cpu' if device == 'cpu' else 0, 'demo',
                              display_resolution=True)
    mp4 = next(Path(folder).glob('*.mp4'))
    show = {k: counts[k] for k in ('preset', 'configuration', 'IN', 'OUT', 'net_flow', 'inside_on_first_frame',
                                   'estimated_inside_end', 'wall_fps', 'note')}
    return str(mp4), show


def build():
    import gradio as gr
    with gr.Blocks(title='PeopleCount demo') as app:
        gr.Markdown('PeopleCount demo: a frozen preset counts people crossing a drawn line in a local video. '
                    'Estimated inside is demo-only and unvalidated.')
        with gr.Row():
            video = gr.Video(label='Local video', sources=['upload'])
            with gr.Column():
                preset = gr.Radio(['RT', 'Acc'], value='RT', label='Preset (frozen)')
                line_json = gr.File(label='Line file (optional; e.g. a locked line)', file_types=['.json'], type='filepath')
                with gr.Row():
                    x1 = gr.Number(label='A x', value=0)
                    y1 = gr.Number(label='A y', value=0)
                    x2 = gr.Number(label='B x', value=0)
                    y2 = gr.Number(label='B y', value=100)
                inside = gr.Radio(['left of A→B', 'right of A→B'], value='right of A→B', label='Inside side')
                device = gr.Radio(['gpu', 'cpu'], value='gpu', label='Device')
        with gr.Row():
            show_line = gr.Button('Preview line')
            go = gr.Button('Run', variant='primary')
        line_img = gr.Image(label='First frame with the line', height=520)
        with gr.Row(elem_id='peoplecount-results'):
            with gr.Column(scale=3, min_width=360):
                gr.Markdown('### Annotated MP4')
                result = gr.Video(label='Annotated MP4', show_label=False, height=560)
            with gr.Column(scale=2, min_width=275):
                counts = gr.JSON(label='Counts', open=True)
                gr.Markdown('The video counters change as events are confirmed. Counts shows the final values.')
        show_line.click(preview, [video, line_json, x1, y1, x2, y2, inside], line_img)
        go.click(run, [video, preset, line_json, x1, y1, x2, y2, inside, device], [result, counts])
    return app


def main(argv=None):
    ap = argparse.ArgumentParser(prog='peoplecount.demo_app')
    ap.add_argument('--port', type=int, default=7860)
    a = ap.parse_args(argv)
    build().launch(server_name='127.0.0.1', server_port=a.port, share=False)


if __name__ == '__main__':
    main()
