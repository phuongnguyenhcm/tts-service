# TTS Service

Microservice FastAPI cho các dịch vụ nội bộ chuyển văn bản thành giọng nói. **Piper TTS** chạy model ONNX trên CPU và hỗ trợ MP3, WAV, PCM. **Edge TTS** cần kết nối Internet và trả MP3. Cả hai có API phát luồng và API tải âm thanh hoàn chỉnh.

## Chạy từ Docker Hub

Image [phuongnguyen7035/tts-service](https://hub.docker.com/r/phuongnguyen7035/tts-service/tags) có hai tag `latest` và `v1.0.0`. Ví dụ dùng `v1.0.0` để cố định phiên bản. Để dùng `latest`, đổi tag trong cả hai lệnh.

Chuẩn bị thư mục triển khai trên máy host với các tệp sau.

```text
.
├── .env
├── models.json
└── models/
    ├── vi_VN-vais1000-medium.onnx
    └── vi_VN-vais1000-medium.onnx.json
```

| Trên máy host | Cách container nhận |
| --- | --- |
| `.env` | Docker đọc qua `--env-file` và truyền các biến môi trường vào container. |
| `models.json` | Mount vào `/app/models.json`. Đây là danh sách model mà API cung cấp. |
| `models/` | Mount vào `/app/models` khi chạy Piper. Mỗi model cần cặp tệp `<tên>.onnx` và `<tên>.onnx.json` trong cùng thư mục. Với cấu hình chỉ dùng Edge TTS, có thể bỏ mount này. |

Tải cả hai tệp của giọng mẫu vào `models/`. [Piper Vietnamese VAIS1000](https://huggingface.co/rhasspy/piper-voices/tree/main/vi/vi_VN/vais1000/medium)

Tạo `models.json` với nội dung mẫu dưới đây. Đường dẫn `voice.model_path` tính từ `/app` trong container.

```json
[
  {
    "id": "piper-vi-fast",
    "description": "Piper tiếng Việt chạy trên CPU",
    "preload": true,
    "max_concurrency": 1,
    "voice": {
      "type": "piper",
      "model_path": "models/vi_VN-vais1000-medium.onnx",
      "length_scale": 1.2
    },
    "normalizer": { "type": "basic" },
    "chunking": { "first_chunk_chars": 180, "max_chunk_chars": 700 }
  },
  {
    "id": "edge-vi",
    "voice": { "type": "edge", "voice": "vi-VN-HoaiMyNeural" }
  }
]
```

Chạy từ thư mục chứa `.env`, `models.json` và `models/`. Hai bind mount dùng chế độ chỉ đọc. [Docker Docs](https://docs.docker.com/engine/storage/bind-mounts/)

```sh
docker pull phuongnguyen7035/tts-service:v1.0.0

docker run -d \
  --name tts-service \
  -p 8000:8000 \
  --env-file .env \
  -v "$(pwd)/models:/app/models:ro" \
  -v "$(pwd)/models.json:/app/models.json:ro" \
  phuongnguyen7035/tts-service:v1.0.0

docker logs tts-service
curl -fsS http://localhost:8000/api/v1/tts/models
```

## Biến môi trường

Nội dung `.env` tối thiểu cho ví dụ Docker ở trên.

```dotenv
APP_HOST=0.0.0.0
APP_PORT=8000
LOG_LEVEL=INFO
MODELS_CONFIG_PATH=/app/models.json
```

| Biến | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `APP_HOST` | `0.0.0.0` | Địa chỉ Uvicorn lắng nghe. |
| `APP_PORT` | `8000` | Cổng trong container. Nếu đổi, cập nhật số bên phải của `-p 8000:8000`. |
| `LOG_LEVEL` | `INFO` | Mức log của Uvicorn. Chấp nhận `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`. |
| `MODELS_CONFIG_PATH` | `/app/models.json` trong Docker | Tệp danh sách model. Đường dẫn tương đối tính từ thư mục gốc ứng dụng. |
| `DEFAULT_MODEL_ID` | Trống | Trường dự phòng trong cấu hình. API hiện yêu cầu truyền `model_id` cho từng yêu cầu. |
| `OPENROUTER_API_KEYS`, `GLM_API_KEYS` | Trống | Danh sách khóa phân cách bằng dấu phẩy, dành cho tích hợp LLM. Phiên bản hiện tại dùng normalizer `basic` và có thể để trống. |
| `LLM_TIMEOUT_SECONDS` | `30` | Thời gian chờ dành cho tích hợp LLM. |
| `MAX_TEXT_CHARS` | `50000` | Giá trị được đọc vào cấu hình. Giới hạn hiện áp dụng ở API là **10.000 ký tự** theo schema của request. |

## Luồng xử lý

1. Khi khởi động, FastAPI đọc `models.json` vào registry và nạp các engine có `preload: true`. Các engine còn lại được nạp khi nhận yêu cầu đầu tiên. Các mục Piper trỏ cùng model với cùng cấu hình có thể dùng chung engine trong một tiến trình.
2. Khi nhận yêu cầu tổng hợp, dịch vụ chọn model theo `model_id`, làm sạch văn bản, chia đoạn rồi chuẩn hóa từng đoạn.
3. Với streaming, các tác vụ chuẩn hóa và tổng hợp trao đổi qua `asyncio.Queue`. Piper tạo PCM để mã hóa sang định dạng được yêu cầu, còn MP3 từ Edge TTS được chuyển trực tiếp đến client.
4. Với chế độ tải file, dịch vụ gom dữ liệu âm thanh vào RAM rồi trả tệp hoàn chỉnh. Registry giới hạn số tác vụ tổng hợp song song qua `max_concurrency`.

## API

Swagger UI có tại [`/docs`](http://localhost:8000/docs).

| Phương thức | Đường dẫn | Kết quả |
| --- | --- | --- |
| GET | `/api/v1/tts/models` | Danh sách model, trạng thái đã nạp và giới hạn xử lý đồng thời. |
| POST | `/api/v1/tts/synthesize/stream` | Luồng dữ liệu âm thanh, kèm thông tin định dạng và sample rate qua header. |
| POST | `/api/v1/tts/synthesize` | Tệp âm thanh hoàn chỉnh với tên `speech.<định dạng>`. |

Hai endpoint POST nhận JSON. `text` và `model_id` là bắt buộc. `output_format` mặc định là `mp3`. `speed` mặc định là `1.0` và nhận giá trị từ `0.25` đến `4.0`. Có thể truyền `voice` để chọn giọng cho Edge TTS và `extra` cho tùy chọn riêng của engine. Piper hỗ trợ `mp3`, `wav` và `pcm`. Edge TTS hỗ trợ `mp3`.

```sh
# Nhận luồng MP3 và lưu các byte khi chúng được gửi tới.
curl -fSN http://localhost:8000/api/v1/tts/synthesize/stream \
  -H 'Content-Type: application/json' \
  -d '{"model_id":"piper-vi-fast","text":"Xin chào Việt Nam","output_format":"mp3"}' \
  -o speech-stream.mp3

# Tải tệp WAV hoàn chỉnh.
curl -fsS http://localhost:8000/api/v1/tts/synthesize \
  -H 'Content-Type: application/json' \
  -d '{"model_id":"piper-vi-fast","text":"Xin chào Việt Nam","output_format":"wav"}' \
  -o speech.wav
```

## RAM cho Piper

Với một model tiếng Việt loại medium chạy trên CPU, một tiến trình và `max_concurrency: 1`, có thể bắt đầu với **1 GiB RAM cho container**. Nếu chọn máy Linux dành riêng cho dịch vụ, **2 GiB RAM cho máy** là mức khởi đầu để chừa bộ nhớ cho hệ điều hành và Docker.

Đo trực tiếp tiến trình Python với `vi_VN-vais1000-medium.onnx` và ONNX Runtime chạy một luồng cho kết quả khoảng **138 MiB sau khi nạp model** và **173 MiB RAM đỉnh khi đọc một câu ngắn**. Đây là số đo của Piper cục bộ. Container phục vụ HTTP có thêm chi phí của ứng dụng và bộ đệm âm thanh.

Theo dõi RAM khi khởi động, khi tổng hợp văn bản dài và khi xử lý số request đồng thời dự kiến. Nạp thêm model, chạy thêm worker hoặc tải file dài có thể làm mức sử dụng RAM tăng. [Docker Docs](https://docs.docker.com/reference/cli/docker/container/stats/)

```sh
docker stats tts-service
```
