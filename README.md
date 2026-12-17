# A3-1 문서 스캐너

사진에서 문서의 네 꼭짓점을 찾아 정면 이미지로 변환하고, 적응형 이진화로 글씨를 선명하게 만드는 OpenCV 스캐너다. [평가 보고서](reports/evaluation.md)와 [사진별 점수](reports/scores.csv)를 확인할 수 있다.

## 실행

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scanner.py photo.jpg --output scanned.png --stages results/stages
python scanner.py photo.jpg --gui --output scanned.png
```

기본 모드는 파일로 결과를 저장하고, `--stages`를 지정하면 원본·블러·엣지·윤곽·원근 보정·이진화 단계도 저장한다. 문서를 검출하지 못하면 종료 코드 2를 반환한다. 데스크톱 환경에서 `--gui`를 사용하면 다섯 단계 창과 블러·Canny 임계값 조절 바를 표시한다. `s`로 저장하고 `q` 또는 Esc로 종료한다. GUI 없는 환경에서는 `--blur 3 --low 20 --high 60`처럼 값을 전달할 수 있다.

## 평가 재현

```bash
python prepare_benchmark.py
python evaluate.py data/benchmark.json
```

최초 데이터 준비에는 인터넷이 필요하다. [Prj2-DocScanner/DocScanner](https://huggingface.co/datasets/Prj2-DocScanner/DocScanner)의 공개 test split(CC BY-NC 4.0)에서 선택한 20장의 사진과 수동 꼭짓점 주석을 사용한다. LMS의 지정 사진 ZIP이나 직접 촬영한 사진을 평가할 경우 `data/benchmark.json`의 각 항목에 `id`, `file`(JSON 기준 상대 경로), `corners`(픽셀 좌표 네 쌍), `condition`을 지정한다. `lighting`, `angle`, `background`, `source_row`는 선택 필드다. 검증 결과에는 조건별 표, 전체·개별 히스토그램, 주석과 검출을 겹친 이미지, 스캔 파일이 포함된다.
