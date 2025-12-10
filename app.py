import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd

from model import load_model, predict_image


# モデルは一度だけロードしてキャッシュ
@st.cache_resource
def get_model():
    model, device = load_model()
    return model, device


def main():
    st.title("Fashion Outfit Classifier 👗👖")
    st.write("画像をアップロードすると、「普通」か「ファッショナブル」かを判定します。")

    st.sidebar.title("Fashion Outfit Classifier")
    st.sidebar.write("アップロードされた画像はおしゃれかどうかを判定します。")

    st.sidebar.write("")

    img_source = st.sidebar.radio("画像のソース", ("画像ファイル", "カメラ"))

    if img_source == "画像ファイル":
      uploaded_file = st.sidebar.file_uploader(
           "画像ファイルを選択してください（jpg / jpeg / png）",
           type=["jpg", "jpeg", "png"])
    elif img_source == "カメラ":
      uploaded_file = st.camera_input("カメラで撮影")

    # uploaded_file = st.file_uploader(
    #     "画像ファイルを選択してください（jpg / jpeg / png）",
    #     type=["jpg", "jpeg", "png"]
    # )

    if uploaded_file is not None:
        # アップロード画像を表示
        image = Image.open(uploaded_file)
        st.image(image, caption="アップロードされた画像", use_column_width=True)

        if st.button("判定する"):
            with st.spinner("推論中..."):
                model, device = get_model()
                score_normal, score_fashion, processed_img = predict_image(image, model, device)

            st.subheader("結果")

            st.image(processed_img, caption="前処理後の画像（背景除去＋1000x1334）",use_column_width=True)
            st.write(f"**Fashion Score:** {score_fashion:.4f} ({score_fashion*100:.2f} %)")
            st.write(f"**Normal Score:** {score_normal:.4f} ({score_normal*100:.2f} %)")

            # 棒グラフで可視化
            df = pd.DataFrame(
                {
                    "label": ["Normal", "Fashion"],
                    "score": [score_normal, score_fashion],
                }
            )
            st.bar_chart(df.set_index("label"))

            if score_fashion > score_normal:
                st.success("このコーデは **ファッショナブル** な傾向があります 🌟")
            else:
                st.info("このコーデは **普通寄り** な印象です 🙂")


if __name__ == "__main__":
    main()
