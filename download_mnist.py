import os
import urllib.request
import gzip
import shutil

def download_mnist(data_dir="data/MNIST"):
    os.makedirs(data_dir, exist_ok=True)

    base_url = "https://ossci-datasets.s3.amazonaws.com/mnist/"

    files = {
        "train-images-idx3-ubyte": "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte": "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte": "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte": "t10k-labels-idx1-ubyte.gz",
    }

    for name, gz_name in files.items():
        gz_path = os.path.join(data_dir, gz_name)
        out_path = os.path.join(data_dir, name)
        url = base_url + gz_name

        # tải file nếu chưa có
        if not os.path.exists(out_path):
            urllib.request.urlretrieve(url, gz_path)
            with gzip.open(gz_path, "rb") as f_in:
                with open(out_path, "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out)
            os.remove(gz_path)
        else:
            continue

if __name__ == "__main__":
    download_mnist()
