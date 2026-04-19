from minio import Minio
from minio.error import S3Error
from dotenv import load_dotenv
import os
import json
import mimetypes  # 自动识别文件的 Content-Type

load_dotenv()

# -------------------------- 配置参数 --------------------------
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "localhost:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "admin")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "")
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "image")
MINIO_ROOT_DIR = "./taobao_search_images"  # 本地图片目录
MAX_FILE_SIZE = 10 * 1024 * 1024 * 1024  # 最大上传文件大小（10GB，可调整）
# -------------------------------------------------------------

CORS_CONFIG = {
    "AllowedOrigins": [
        "http://localhost:8000",  # 本地前端地址
        #"http://192.168.12.20:3000",  # 局域网地址
    ],
    "AllowedMethods": ["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    "AllowedHeaders": ["*"],
    "ExposeHeaders": ["ETag", "Content-Length"],
    "MaxAgeSeconds": 3600,
    "AllowCredentials": True
}

# 初始化 MinIO 客户端
client = Minio(
    MINIO_ENDPOINT,
    access_key=MINIO_ACCESS_KEY,
    secret_key=MINIO_SECRET_KEY,
    secure=False,
    region="us-east-1"  # 避免区域验证失败
)


# 新增：配置Bucket的跨域（CORS）规则
def configure_bucket_cors(bucket_name):
    try:
        # 直接设置跨域规则（不再读取原有配置，避免版本兼容问题）
        client.set_bucket_cors(bucket_name, [CORS_CONFIG])
        print(f"✅ 存储桶 {bucket_name} 跨域规则配置成功")
    except S3Error as e:
        # 捕获可能的错误（比如权限不足、Bucket不存在）
        print(f"❌ 跨域规则配置失败：{e}")
    except Exception as e:
        # 兼容极低版本SDK的兜底提示
        print(f"⚠️  跨域配置接口调用异常（可能SDK版本过低）：{e}")
        print("   建议手动在MinIO控制台配置跨域规则，或升级MinIO SDK：pip install minio --upgrade")


# 检查存储桶并设置公共可读
def check_bucket(bucket_name):
    if not client.bucket_exists(bucket_name):
        client.make_bucket(bucket_name)
        print(f"通用文件桶 {bucket_name} 创建成功")
    # 公共可读策略（文件可通过链接下载/访问）
    policy = {
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Allow",
            "Principal": "*",
            "Action": ["s3:GetObject"],
            "Resource": [f"arn:aws:s3:::{bucket_name}/*"]
        }]
    }
    client.set_bucket_policy(bucket_name, json.dumps(policy))

    # 2. 新增：配置跨域规则
    # configure_bucket_cors(bucket_name)


# 通用文件上传（自动适配类型+分块上传大文件）
type = set()
def upload_file(local_file_path, object_name, bucket_name):
    # 检查文件大小
    file_size = os.path.getsize(local_file_path)
    if file_size > MAX_FILE_SIZE:
        print(f"❌ 文件 {os.path.basename(local_file_path)} 过大（{file_size/1024/1024:.2f}MB），跳过")
        return

    # 自动识别 Content-Type
    content_type, _ = mimetypes.guess_type(local_file_path)
    if not content_type:
        content_type = "application/octet-stream"  # 兜底类型
    type.add(content_type)
    try:
        object_name = object_name.split('\\')[-1]
        # 小文件直接上传，大文件自动分块
        client.fput_object(
            bucket_name=bucket_name,
            object_name=object_name,
            file_path=local_file_path,
            content_type=content_type,
            part_size=50 * 1024 * 1024  # 50MB 分块（大文件用）
        )
        # 生成文件访问链接
        file_url = f"http://{MINIO_ENDPOINT}/{bucket_name}/{object_name}"
        print(f"✅ 文件上传成功：{os.path.basename(local_file_path)} -> {file_url}")
    except S3Error as e:
        print(f"❌ 文件上传失败：{os.path.basename(local_file_path)} -> {e}")


# 批量上传目录下所有文件
def batch_upload_images(bucket_name):
    check_bucket(bucket_name)
    LOCAL_FILE_DIR = os.path.join(MINIO_ROOT_DIR)
    # 定义支持的图片后缀名（可自行增删）
    IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp'}
    # 遍历所有文件（不含目录）
    for root, dirs, files in os.walk(LOCAL_FILE_DIR):
        for file in files:
            # 获取文件后缀名，转小写
            file_ext = os.path.splitext(file)[1].lower()  
            # 只处理图片文件
            if file_ext in IMAGE_EXTENSIONS:
                local_file_path = os.path.join(root, file)
                # 保留原目录结构作为对象名
                object_name = os.path.relpath(local_file_path, LOCAL_FILE_DIR)
                upload_file(local_file_path, object_name, bucket_name)
                print(f"已上传图片：{object_name}")

    print("图片批量上传完成！")
if __name__ == "__main__":
    batch_upload_images(bucket_name=MINIO_BUCKET)