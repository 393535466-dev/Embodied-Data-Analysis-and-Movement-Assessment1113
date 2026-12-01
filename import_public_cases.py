"""Import the three attributed public videos locally; never calls a model API."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.request import urlopen

from episode import EpisodeStore
from inspection import InspectionStore, dump

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ffmpeg', default=shutil.which('ffmpeg'), help='FFmpeg executable path')
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data'/'review')
    args = parser.parse_args()
    if not args.ffmpeg:
        parser.error('需要 FFmpeg；请安装或通过 --ffmpeg 指定已有可执行文件。')
    records = InspectionStore(args.data_dir)
    episodes = EpisodeStore(records)
    mapping_file = args.data_dir/'examples.json'
    mapping = json.loads(mapping_file.read_text()) if mapping_file.exists() else {}
    catalog = json.loads((ROOT/'docs'/'public-cases.json').read_text())
    for number, case in enumerate(catalog, 1):
        saved = mapping.get(case['slug'], {})
        if saved and all(records.record_path(saved[k]).exists() for k in ('capture_id', 'preflight_capture_id')):
            print(f"保留已有案例：{case['title']}")
            continue
        with urlopen(case['url'], timeout=45) as response:
            raw = response.read(case['bytes']+1)
        if len(raw) != case['bytes'] or hashlib.sha256(raw).hexdigest() != case['sha256']:
            raise ValueError(f"{case['title']} 来源内容已变化，停止导入；请重新核验来源。")
        with tempfile.TemporaryDirectory() as folder:
            video_path = Path(folder)/'source.mp4'
            video_path.write_bytes(raw)
            frame = subprocess.run([args.ffmpeg, '-v', 'error', '-i', str(video_path),
                                    '-frames:v', '1', '-f', 'image2pipe', '-vcodec', 'mjpeg', '-'],
                                   check=True, capture_output=True, timeout=30).stdout
        photo = records.create(f"案例{number}·{case['title']}·前置首帧.jpg", frame,
                               {'width':640,'height':480,'duration':0,'decoded':True})
        video = records.create(f"案例{number}·{case['title']}·公开机器人视频.mp4", raw,
                               {'width':640,'height':480,'duration':case['duration'],'decoded':True})
        goal = case['goal']+f" 公开演示素材，发布视频已加速 {case['source_speed']} 倍；时间用发布视频的秒数。首帧用于前置分析，不是另行采集的照片。只按可见证据复核，不推断真实运动速度。"
        for record in (photo, video):
            episodes.task(record['id'], {'goal':goal,'success_criteria':case['success_criteria']})
            saved_record = records.read(record['id'])
            saved_record['source_context'] = {k:case[k] for k in ('url','source_page','source_speed','source_section','sha256')}
            saved_record['media']['metadata_source'] = '已核验来源清单；SHA-256 匹配，FFmpeg 解码首帧'
            dump(records.record_path(record['id']), saved_record)
        mapping[case['slug']] = {'capture_id':video['id'],'preflight_capture_id':photo['id']}
        dump(mapping_file, mapping)
        print(f"已导入：{case['title']}（{case['duration']} 秒）；尚未调用模型。")


if __name__ == '__main__':
    main()
