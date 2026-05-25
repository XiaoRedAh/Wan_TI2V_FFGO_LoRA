# FFGO 数据构建图示（备份）

此文件仅用于存放图示，可选阅读。

```mermaid
flowchart TD
  A[Collect videos] --> B[Manual selection]
  B --> C[Trim to 81 frames]
  C --> D[Extract first frame]
  D --> E[Manual object list]
  E --> F[Gemini extraction]
  F --> G[SAM2 RGBA]
  E --> H[Gemini removal]
  H --> I[Clean background]
  G --> J[Compose first frame]
  I --> J
  J --> K[Gemini caption]
  K --> L[Training pair]
```
