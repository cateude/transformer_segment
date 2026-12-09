"""
下载并整理 Pascal VOC 2012 数据集到项目目录结构
尝试多个下载源
"""
import shutil
import tarfile
import urllib.request
from pathlib import Path


print("正在下载 Pascal VOC 2012 数据集...")
print("文件大小约 2GB，请耐心等待\n")

# 多个下载源（按速度排：thor 支持 Range、实测 ~1MB/s）
urls = [
    "https://thor.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar",
    "http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar",
    "https://pjreddie.com/media/files/VOCtrainval_11-May-2012.tar",
]

tar_path = Path("voc2012.tar")
voc_root = Path("voc_download")

# 下载文件（带进度显示）
def download_with_progress(url, filepath):
    def reporthook(count, block_size, total_size):
        if total_size > 0:
            percent = min(int(count * block_size * 100 / total_size), 100)
            mb_downloaded = count * block_size / 1024 / 1024
            mb_total = total_size / 1024 / 1024
            print(f"\r下载进度: {percent}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)", end='', flush=True)
        else:
            mb_downloaded = count * block_size / 1024 / 1024
            print(f"\r已下载: {mb_downloaded:.1f} MB", end='', flush=True)

    urllib.request.urlretrieve(url, filepath, reporthook)
    print()  # 换行

if not tar_path.exists():
    success = False
    for i, url in enumerate(urls):
        try:
            print(f"尝试源 {i+1}/{len(urls)}: {url}")
            download_with_progress(url, tar_path)
            print("下载完成！")
            success = True
            break
        except Exception as e:
            print(f"\n下载失败: {e}")
            if tar_path.exists():
                tar_path.unlink()  # 删除不完整的文件
            if i < len(urls) - 1:
                print("尝试下一个源...\n")

    if not success:
        print("\n所有下载源均失败。")
        print("请手动下载 VOCtrainval_11-May-2012.tar 并放到项目根目录，重命名为 voc2012.tar")
        print("官方下载页: http://host.robots.ox.ac.uk/pascal/VOC/voc2012/")
        exit(1)
else:
    print("发现已下载的文件，跳过下载")

# 解压
print("\n正在解压文件...")
voc_root.mkdir(exist_ok=True)
with tarfile.open(tar_path, 'r') as tar:
    tar.extractall(voc_root, filter="data")  # py3.12+ 需显式指定 filter，否则报 DeprecationWarning
print("解压完成！")

# VOC 数据集路径
voc_base = voc_root / "VOCdevkit" / "VOC2012"
jpeg_dir = voc_base / "JPEGImages"
mask_dir = voc_base / "SegmentationClass"
splits_dir = voc_base / "ImageSets" / "Segmentation"

# 目标路径
data_root = Path("data")

# 读取划分文件并复制
for split in ["train", "val"]:
    print(f"\n整理 {split} 数据...")

    # 目标目录必须先建出来，否则 shutil.copy2 直接 FileNotFoundError
    (data_root / "images" / split).mkdir(parents=True, exist_ok=True)
    (data_root / "masks" / split).mkdir(parents=True, exist_ok=True)

    # 读取文件列表
    split_file = splits_dir / f"{split}.txt"
    with open(split_file, 'r') as f:
        file_ids = [line.strip() for line in f.readlines()]

    print(f"  找到 {len(file_ids)} 个样本")

    # 复制图像和mask
    for i, file_id in enumerate(file_ids):
        if (i + 1) % 100 == 0:
            print(f"  已处理 {i + 1}/{len(file_ids)}")

        # 复制图像
        src_image = jpeg_dir / f"{file_id}.jpg"
        dst_image = data_root / "images" / split / f"{file_id}.jpg"
        shutil.copy2(src_image, dst_image)

        # 复制mask
        src_mask = mask_dir / f"{file_id}.png"
        dst_mask = data_root / "masks" / split / f"{file_id}.png"
        shutil.copy2(src_mask, dst_mask)

    print(f"  {split} 数据整理完成")

print("\n" + "="*50)
print("数据集整理完成！")
print(f"训练集: {len(open(splits_dir / 'train.txt').readlines())} 张")
print(f"验证集: {len(open(splits_dir / 'val.txt').readlines())} 张")
print("="*50)
print("\n可以删除 voc2012.tar 和 voc_download 目录以节省空间（可选）")
