#!/usr/bin/env python3
"""Sort the videos and pictures under data/ into data/media/ by topic (12/04, user request).

The originals stay where they are: the docs link to them and the scripts write there. data/media/ holds
HARD LINKS to them (no extra disk space; deleting a link leaves the original). Run it again after new runs:
existing links are kept, new files are added, and data/media/README.md (the index) is rewritten.

  python3 tools/organize_media.py
"""
from __future__ import annotations

import os
import re
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
MEDIA = DATA / "media"

# (folder, description, rule on the path relative to data/) -- first match wins
VIDEO_RULES = [
    ("01_공사장_전체임무", "출발 → 계단 오르기 → 마커 → 용접 → 계단 내리기 → 복귀 (12/04, S7)", r"videos/nav_s7_(full|sens)\d+\.mp4$"),
    ("02_공사장_용접", "데크에서 마커 접근 + 용접 시험 (12/04, S6)", r"videos/nav_s6_deck\d+\.mp4$"),
    ("03_공사장_마커접근", "ArUco 마커 보고 작업 자리로 (12/04, S4)", r"videos/nav_s4_(deck|zone)\d+\.mp4$"),
    ("04_공사장_지도주행", "공사장 지도 만들기와 첫 전체 주행 (12/03~04, S3)", r"videos/nav_s3_(full1|m1_lower)\.mp4$"),
    ("05_계단과제_용접", "계단 오르내리기 + 작업대 용접 과제 (12/01)", r"videos/(nav|weld)_task.*\.mp4$"),
    ("06_작업대_용접", "작업대에서 용접선 따라가기 시험 (sim_weld, 12/01~02)", r"videos/weld_.*\.mp4$"),
    ("07_15-18cm_계단", "15~18 cm 계단 정책(f9/f15/f18)과 그 주행 (11/22~24)", r"videos/(f9_|f15_|nav_g\d+_|nav_r\d+_|nav_n3_).*\.mp4$"),
    ("08_방_내비게이션", "방과 5.6 cm 계단에서 SLAM·AMCL·Nav2 주행 (11/23)", r"videos/nav_.*\.mp4$"),
    ("09_보행정책_시험", "보행 정책 학습·평가 영상(r1, b1, v1~v5, 18 Hz 등, 11/08~)", r"videos/.*\.mp4$"),
]
PHOTO_RULES = [
    ("01_공사장_세트장", "세트장 렌더(전경, 계단, 데크, 시점별)", r"outputs/site/(views|view_[a-z_]+|plan)\.png$"),
    ("02_공사장_결과", "주행·용접 장면 모음과 빛 효과 확인", r"outputs/site/[^/]+\.(png|jpg)$"),
    ("03_공사장_팔카메라", "주행 중 팔 카메라가 본 영상(실행별 폴더)", r"outputs/site/cam_[^/]+/[^/]+\.jpg$"),
    ("04_지도", "공사장 바닥층 지도와 15 cm 계단 주행 그림", r"outputs/nav/[^/]+\.png$"),
    ("05_방_SLAM", "방 SLAM 비교 그림", r"outputs/room/[^/]+\.png$"),
    ("06_작업대_용접", "작업대 용접 시험의 보기·지나가기 장면", r"outputs/weld/[^/]+\.png$"),
    ("07_보행영상_스틸", "보행 정책 영상에서 뽑은 장면", r"videos/.*\.png$"),
    ("08_실물_기록", "실물 로봇·젯슨 기록과 사용자가 찍은 출력물 사진", r"(outputs/jetson_[^/]+|photos)/[^/]+\.(png|jpg|jpeg)$"),
]
# a few to look at first
PICKS = {
    "nav_s7_full4.mp4": "전체 임무 + 비드가 식는 색이 보이는 근접 장면 (가장 먼저 볼 영상)",
    "nav_s7_full5.mp4": "전체 임무, 용접이 가장 잘 된 회차 (덮은 비율 95 %, 옆 오차 1.08 mm)",
    "nav_s3_full1.mp4": "공사장 첫 전체 주행 (용접 없이 내비게이션 + 계단)",
    "nav_s6_deck5.mp4": "데크에서 처음 끝까지 된 용접",
    "weld_w2_servo.mp4": "작업대에서 카메라 보정으로 용접선 따라가기",
    "r1_stairs56_blind_quarter.mp4": "보행 정책 r1의 5.6 cm 계단 (블라인드)",
}
SKIP = re.compile(r"^(media|pydeps|pydeps_ros|logs|tmp)/|outputs/weld/seamdata|outputs/site/tex/")


def link(src: Path, dst: Path) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return False
    os.link(src, dst)
    return True


def main():
    files = sorted(p for p in DATA.rglob("*") if p.is_file() and p.suffix.lower() in (".mp4", ".png", ".jpg", ".jpeg"))
    placed, added, other = defaultdict(list), 0, []
    for p in files:
        rel = p.relative_to(DATA).as_posix()
        if SKIP.search(rel):
            continue
        rules = VIDEO_RULES if p.suffix == ".mp4" else PHOTO_RULES
        kind = "영상" if p.suffix == ".mp4" else "사진"
        for folder, _, rx in rules:
            if re.search(rx, rel):
                sub = p.parent.name if folder == "03_공사장_팔카메라" else ""
                if folder == "07_보행영상_스틸" and p.parent.name != "videos":
                    sub = p.parent.name
                dst = MEDIA / kind / folder / sub / p.name
                added += link(p, dst)
                placed[(kind, folder)].append(rel)
                break
        else:
            other.append(rel)
            added += link(p, MEDIA / ("영상" if p.suffix == ".mp4" else "사진") / "99_기타" / p.name)
            placed[("영상" if p.suffix == ".mp4" else "사진", "99_기타")].append(rel)
    for name, why in PICKS.items():
        src = next((p for p in files if p.name == name), None)
        if src is not None:
            added += link(src, MEDIA / "영상" / "00_추천" / name)
            placed[("영상", "00_추천")].append(src.relative_to(DATA).as_posix())

    desc = {("영상", f): d for f, d, _ in VIDEO_RULES}
    desc.update({("사진", f): d for f, d, _ in PHOTO_RULES})
    desc[("영상", "00_추천")] = "먼저 볼 영상"
    desc[("영상", "99_기타")] = desc[("사진", "99_기타")] = "규칙에 안 맞은 것"
    lines = ["# data/media: 영상과 사진 분류", "",
             "`tools/organize_media.py`가 만듭니다. 원본은 원래 자리(`data/videos/`, `data/outputs/...`)에 그대로 있고, "
             "여기 있는 것은 **하드링크**라 용량을 더 쓰지 않습니다. 여기서 지워도 원본은 남습니다. "
             "새 주행 뒤에 다시 돌리면 새 파일만 더해집니다.", ""]
    for kind in ("영상", "사진"):
        lines += [f"## {kind}", "", "| 폴더 | 내용 | 개수 |", "| --- | --- | --- |"]
        for (k, folder), items in sorted(placed.items()):
            if k == kind:
                lines.append(f"| `{kind}/{folder}/` | {desc.get((kind, folder), '')} | {len(items)} |")
        lines.append("")
    lines += ["## 추천 영상", ""] + [f"- `{n}`: {w}" for n, w in PICKS.items()] + [""]
    (MEDIA / "README.md").write_text("\n".join(lines), encoding="utf-8")
    n_v = sum(len(v) for (k, f), v in placed.items() if k == "영상" and f != "00_추천")
    n_p = sum(len(v) for (k, f), v in placed.items() if k == "사진")
    print(f"media: {n_v} videos, {n_p} pictures sorted ({added} new links); other: {len(other)}")
    for (k, f), v in sorted(placed.items()):
        print(f"  {k}/{f}: {len(v)}")
    for o in other[:20]:
        print("  unsorted:", o)


if __name__ == "__main__":
    main()
