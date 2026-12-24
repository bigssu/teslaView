# dashsplat (Rust, Tesla Model Y HW4)

테슬라 대시캠 영상으로 주행을 3D 장면으로 만들고 브라우저에서 다시 봅니다. 도로와 건물, 나무, 주변 차량,
그리고 차 뒤에서 따라가며 찍은 듯한 AI 영상까지 만듭니다.

[R44VC0RP/dashsplat](https://github.com/R44VC0RP/dashsplat)을 옮긴 것입니다. 원본은 리눅스 서버용 Python/C++이고,
여기서는 AI 추론을 뺀 모든 단계를 Rust로 다시 써서 Windows PC 한 대에서 돌아갑니다. 카메라 초기값은 HW4 Model Y에
맞췄습니다.

## 준비물

- Windows 10/11 64비트, NVIDIA RTX 30/40 (비디오 메모리 12GB), 드라이버 572 이상
- 디스크 여유 공간: AI 모델 약 25GB, 그리고 주행 **1분마다 약 15~20GB** (계산값. 작업 파일이라 장면이 완성되면 지워도 됨)
- 프로그램 세 가지 (PowerShell에서 한 번만):

```powershell
winget install Python.Python.3.12
winget install Gyan.FFmpeg
winget install Microsoft.VCRedist.2015+.x64
```

설치한 뒤 PowerShell 창을 **닫고 새로 여세요**. 열려 있던 창은 새 프로그램을 찾지 못합니다.

## 설치

`dashsplat-windows-x64.zip`을 `C:\dashsplat`처럼 **짧은 경로**에 풉니다. 그 폴더에서 AI 환경을 설치합니다.

```powershell
powershell -ExecutionPolicy Bypass -File ai\setup.ps1
```

중간에 끊기면 같은 명령을 다시 실행하면 됩니다.

## 사용

`dashsplat.exe`를 더블클릭하면 창이 열립니다. 설치 상태 확인, 영상 폴더 고르기, 구간과 옵션 선택, 실행과 중지, 진행 상황,
3D 결과 보기까지 모두 여기서 할 수 있습니다. AI 환경도 창의 '설치·점검'에서 설치됩니다.

- **새 작업**: TeslaCam 폴더나 USB를 열면 안의 주행을 모두 찾습니다. 주행을 고르고, 카메라 화면을 보며 구간을 정한 뒤 실행합니다.
- **중지**해도 끝난 단계는 남습니다. 같은 이름으로 다시 실행하면 이어서 합니다. 작업 중에는 PC가 절전으로 들어가지 않습니다.
- `RecentClips`처럼 여러 주행이 섞인 폴더는 주행별로 나눠 담아야 합니다. `SavedClips` 안의 폴더는 그대로 쓰면 됩니다.

명령으로도 똑같이 할 수 있습니다.

```powershell
.\dashsplat run D:\TeslaCam\SavedClips\2026-12-01_07-20-11 --name morning
.\dashsplat serve
```

`run`은 끝난 단계를 기억합니다. 끄거나 오류가 나도 같은 명령으로 이어서 합니다(`--from`과 `--recalibrate`는 빼고
실행하세요. 넣으면 그 단계부터 처음부터 다시 합니다). 도로와 차량이 보이는 미리보기가 먼저
나오고, 건물과 AI 영상은 완성되는 구간부터 차례로 붙습니다. `run`이 도는 동안에도 다른 창에서 `serve`로 볼 수 있습니다.

| 옵션 | 뜻 |
|---|---|
| `--quality preview` | 미리보기까지만 |
| `--window 60 120` | 주행의 60~120초만 사용 |
| `--clip none` / `--clip 70 90` | AI 영상을 만들지 않음 / 70~90초만 |
| `--from masks` | 그 단계부터 다시 |
| `--recalibrate` | 카메라를 다시 보정 (앞유리나 카메라를 교체한 뒤) |

`dashsplat status`는 주행별로 끝난 단계와 걸린 시간을 보여 줍니다.

## 영상 고르기

- **첫 주행이 중요합니다.** 첫 영상으로 이 차의 카메라 위치와 렌즈를 보정해 `rig` 폴더에 저장하고, 다음부터는 그 값을
  확인만 하고 씁니다. 낮에 2분 넘게 달리고 좌우 회전이 섞인 영상이 좋습니다.
- 카메라 6대(앞, 뒤, 좌우 리피터, 좌우 필러) 파일이 모두 있어야 합니다.
- 속도와 조향 정보가 영상에 들어 있어야 합니다. 차량 소프트웨어 **2025.44.25 이상**에서 녹화한 영상에 들어 있습니다.
- 소프트웨어 2026.20부터는 영상이 기본으로 암호화됩니다. 차에서 암호화를 끄고 녹화하거나, dashcam.tesla.com에서 먼저
  푸세요.

영상과 장면에는 GPS 위치가 들어 있습니다. `serve`는 이 PC에서만 열리고, `drives`, `scenes`, `rig` 폴더는 git에 올라가지
않습니다.

## 차체 가림막 고치기

카메라에 찍힌 내 차 부분은 `rig\masks`의 PNG에서 검은색입니다. 장면에 차체 색이 묻어나면 그림판으로 해당 카메라의
검은 영역을 넓히고 `--from calibration`으로 다시 실행하세요. PNG를 지우면 다음 `--recalibrate` 때 새로 만듭니다.

## 폴더

| 폴더 | 내용 |
|---|---|
| `rig` | 이 차의 카메라 보정값. 지우면 다음 주행에서 다시 보정 |
| `drives\<이름>` | 작업 파일. 장면을 다 만든 뒤 지워도 됨 |
| `scenes\<이름>` | 뷰어가 보여 주는 결과 |
| `ai` | AI 모델을 돌리는 Python |
| `crates` | Rust 코드. 단계와 파일 형식은 [docs/PORTING.md](docs/PORTING.md) |

## 라이선스

코드는 원본과 같은 Apache-2.0입니다. 기본으로 쓰는 AI 모델 여러 개가 **비상업용**이라, 만든 결과물도 개인 용도로만 쓸
수 있습니다([ai/README.md](ai/README.md)). 뷰어의 자동차는 Model 3 모델(CC BY 4.0, [NOTICE](NOTICE))을 Model Y 크기로
늘린 것입니다. Tesla와 관계없는 프로젝트입니다.

## 개발

```sh
cargo test --release --workspace
cargo build --release -p dashsplat
cd viewer && bun install && bun run build
```
