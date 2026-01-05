import argparse
import requests
import os
import sys

def main():

    parser = argparse.ArgumentParser(
        description="Send an image to the Vehicle Damage Classification API"
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the vehicle image file (jpg/png)"
    )

    parser.add_argument(
        "--url",
        type=str,
        default="http://localhost:9696/predict",
        help="Prediction API endpoint"
    )

    args = parser.parse_args()

    image_path = args.image
    url = args.url

    if not os.path.exists(image_path):
        print(f"Error: File not found -> {image_path}")
        sys.exit(1)

    with open(image_path, "rb") as f:
        files = {"file": f}
        response = requests.post(url, files=files)

    if response.status_code != 200:
        print("Request failed:", response.text)
        sys.exit(1)

    print("\nPrediction Result")
    print("-----------------")
    print(response.json())


if __name__ == "__main__":
    main()
