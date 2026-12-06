import os
import warnings

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("ABSL_CPP_MIN_LOG_LEVEL", "3")

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    module=r"google\.protobuf\.symbol_database",
)

from app import create_app

app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=True, port=5000)