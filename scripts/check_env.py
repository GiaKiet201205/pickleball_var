"""Kiểm tra môi trường:  python scripts/check_env.py"""
import importlib, platform, sys

print(f"Python {sys.version.split()[0]} ({platform.system()})")
if not (3, 9) <= sys.version_info[:2] <= (3, 12):
    print("  [!] Khuyến nghị Python 3.10-3.12")
ok = True
for mod in ["numpy", "cv2", "yaml", "scipy", "tqdm", "pandas", "ultralytics", "streamlit"]:
    try:
        m = importlib.import_module(mod); print(f"  [OK] {mod:<12} {getattr(m, '__version__', '')}")
    except Exception as e:
        ok = False; print(f"  [X ] {mod:<12} {e.__class__.__name__}")
try:
    import torch
    print(f"  [OK] torch        {torch.__version__}")
    if torch.cuda.is_available():
        print(f"       GPU: {torch.cuda.get_device_name(0)}  ({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB VRAM)")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        print("       GPU: Apple MPS")
    else:
        print("       [!] KHÔNG có GPU CUDA -> train sẽ rất chậm (nên dùng Colab/Kaggle: xem notebooks/train_colab.ipynb)")
except Exception as e:
    ok = False; print(f"  [X ] torch  {e}")
print("\nMôi trường SẴN SÀNG." if ok else "\nCòn thiếu thư viện -> chạy lại setup.")
