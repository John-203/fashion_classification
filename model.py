import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
from rembg import remove
from io import BytesIO

def resize_to_canvas(img_rgba):
    """
    透明背景の RGBA 画像をアスペクト比を保ったままリサイズし、
    (1000 x 1334) のキャンバスの中央に配置する。
    """
    TARGET_W = 1000
    TARGET_H = 1334

    # 元画像のサイズ
    w, h = img_rgba.size

    # ---- アスペクト比を維持したスケール計算 ----
    scale = min(TARGET_W / w, TARGET_H / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    img_resized = img_rgba.resize((new_w, new_h), Image.LANCZOS)

    # ---- 目標サイズの透明キャンバスを作成 ----
    canvas = Image.new("RGBA", (TARGET_W, TARGET_H), (0, 0, 0, 0))

    # 中央に貼り付け
    offset_x = (TARGET_W - new_w) // 2
    offset_y = (TARGET_H - new_h) // 2
    canvas.paste(img_resized, (offset_x, offset_y))

    return canvas


def preprocess_uploaded_image(pil_image):
    """
    Streamlit などでアップロードされた PIL 画像に対して、
    rembg による背景除去 + 1000x1334 のキャンバスにリサイズを行い、
    モデル入力用の RGB 画像を返す。
    """
    # いったんバイト列に変換（rembg が bytes を受け取るため）
    buf = BytesIO()
    pil_image.save(buf, format="PNG")
    input_bytes = buf.getvalue()

    # rembg による人物セグメンテーション（背景除去）
    output_bytes = remove(input_bytes)
    img_rgba = Image.open(BytesIO(output_bytes)).convert("RGBA")

    # 1000×1334 に統一（透明キャンバス中央に配置）
    final_rgba = resize_to_canvas(img_rgba)

    # モデルは 3 チャンネル RGB を想定しているので、RGBA → RGB に変換
    final_rgb = final_rgba.convert("RGB")

    return final_rgb


# 推論時の前処理
val_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]),
])

def get_device():
    """GPU が使えれば cuda, 使えなければ cpu を返す。"""
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(weight_path: str = "fashion_model.pth"):
    """
    学習済み EfficientNet-B0 をロードして返す。
    weight_path: 学習済みモデル (.pth) のパス
    return: (model, device)
    """
    device = get_device()

    # ImageNet 事前学習済み EfficientNet-B0
    model = models.efficientnet_b0(
        weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1
    )

    # 出力層を 2 クラス用に置き換え
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 2)

    # 学習済み重みをロード
    state = torch.load(weight_path, map_location=device)
    model.load_state_dict(state)

    model.to(device)
    model.eval()
    return model, device


def predict_image(image, model, device):
    """
    image: PIL.Image.Image または 画像ファイルパス (str)
    model: 学習済みモデル
    device: "cuda" または "cpu"
    """
    # 文字列ならパスとして読み込む
    if isinstance(image, str):
        pil_img = Image.open(image).convert("RGB")
    else:
        # Streamlit のアップロードファイル（PIL.Image）を想定
        pil_img = image.convert("RGB")

    # ==== ここで前処理（rembg + 1000x1334 リサイズ） ====
    preprocessed_img = preprocess_uploaded_image(pil_img)

    # その後、学習時と同じ transform を適用
    img_tensor = val_tf(preprocessed_img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(img_tensor)
        prob = F.softmax(logits, dim=1)[0]  # tensor shape=[2]

    score_normal  = float(prob[0].item())
    score_fashion = float(prob[1].item())  # fashion の確率（0~1）

    return score_normal, score_fashion, preprocessed_img  # ← 前処理後の画像も返したければ

