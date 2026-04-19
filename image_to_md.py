import os
import glob
from utils import create_gem_llm, encode_image_to_base64, parse_content, get_files
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from tqdm import tqdm

load_dotenv()

llm = create_gem_llm(model=os.getenv('OCR_LLM_MODEL'))


def extract_text_from_image(image_path):
    try:
        prompt = """
                请严格按照以下要求处理这张图片：
                1. 提取图片中的所有文字，包括标题、正文、参数、备注、小字等，不要遗漏任何内容；
                2. 过滤掉无意义的乱码、特殊符号、重复内容；
                3. 将提取的文字整理成一段逻辑通顺、结构清晰的完整段落。
                4. 如果图片中没有文字，跳过这张图片，不需要输出任何内容。
                """
        # 1. 编码图片
        image_data_url = encode_image_to_base64(image_path)

        # 2. 构建符合 LangChain 规范的多模态消息内容
        message_content = [
            # 文本提示（Prompt）
            {"type": "text", "text": prompt},
            # 图片内容
            {
                "type": "image_url",
                "image_url": {"url": image_data_url}  # 注意这里传的是 Data URL
            }
        ]

        # 3. 封装成 HumanMessage 并调用 LLM
        message = HumanMessage(content=message_content)

        # Gemini 的 invoke 可能会因为安全设置等原因失败，加个 try/except
        response = llm.invoke([message])

        # 返回提取到的文字，去掉首尾空格
        return parse_content(response.content)

    except Exception as e:
        print(f"  ❌ 提取图片 {image_path} 文字失败: {e}")
        return ""  # 失败则返回空字符串


def main():
    print("开始扫描本地图片文件...")

    # 直接调用我们写好的函数
    base_dir = "taobao_search_images"
    product_data = get_files(base_dir)
    # print(product_data)

    if not product_data:
        print("未找到任何有效的产品图片数据！")
        return

    # product_name 是产品名，image_list 是它对应的图片列表
    for product_name, image_list in tqdm(
            product_data.items(),
            desc="📦 整体产品处理进度",
            unit="产品",
            colour="blue"
    ):
        print(f"\n==========================================")
        print(f"开始处理产品: 【{product_name}】 (共 {len(image_list)} 张图)")
        print(f"==========================================")

        all_raw_texts = []

        # 遍历该产品的所有图片进行 OCR
        for img_path in tqdm(
                image_list,
                desc=f"🖼️ {product_name} 图片处理",
                unit="张",
                colour="green",
                leave=False  # 处理完该产品后，自动清除该进度条，避免界面混乱
        ):
            raw_text = extract_text_from_image(img_path)  # 调用上一版本的 OCR 函数
            if raw_text:
                all_raw_texts.append(raw_text)

        if not all_raw_texts:
            print(f"  ⚠️ 未能从【{product_name}】的图片中提取到文字，跳过。")
            continue
        combined_raw_text = "\n\n".join(all_raw_texts)

        md_filepath = f"{base_dir}/{product_name}/{product_name}.md"
        with open(md_filepath, "w", encoding="utf-8") as f:
            f.write(f"# {product_name}\n\n")
            f.write(combined_raw_text)

        print(f"🎉 处理完成！文案已保存至: {md_filepath}")


if __name__ == "__main__":
    main()
