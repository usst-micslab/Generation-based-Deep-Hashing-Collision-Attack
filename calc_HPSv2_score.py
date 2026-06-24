import os
import torch
from PIL import Image
import matplotlib.pyplot as plt
from models.hpsv2.src.open_clip import create_model_and_transforms, get_tokenizer
import warnings
from typing import Union

warnings.filterwarnings("ignore", category=UserWarning)
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

model_dict = {}
device = 'cuda' if torch.cuda.is_available() else 'cpu'


def initialize_model():
    if not model_dict:
        model, preprocess_train, preprocess_val = create_model_and_transforms(
            'ViT-H-14',
            'laion2B-s32B-b79K',
            precision='amp',
            device=device,
            jit=False,
            force_quick_gelu=False,
            force_custom_text=False,
            force_patch_dropout=False,
            force_image_size=None,
            pretrained_image=False,
            image_mean=None,
            image_std=None,
            light_augmentation=True,
            aug_cfg={},
            output_dict=True,
            with_score_predictor=False,
            with_region_predictor=False
        )
        model_dict['model'] = model
        model_dict['preprocess_val'] = preprocess_val


def score(img_path: Union[list, str, Image.Image], prompt: str, cp: str) -> list:
    initialize_model()
    model = model_dict['model']
    preprocess_val = model_dict['preprocess_val']

    checkpoint = torch.load(cp, map_location=device)
    model.load_state_dict(checkpoint['state_dict'])
    tokenizer = get_tokenizer('ViT-H-14')
    model = model.to(device)
    model.eval()

    if isinstance(img_path, list):
        result = []
        for one_img_path in img_path:
            # Load your image and prompt
            with torch.no_grad():
                # Process the image
                if isinstance(one_img_path, str):
                    image = preprocess_val(Image.open(one_img_path)).unsqueeze(0).to(device=device, non_blocking=True)
                elif isinstance(one_img_path, Image.Image):
                    image = preprocess_val(one_img_path).unsqueeze(0).to(device=device, non_blocking=True)
                else:
                    raise TypeError('The type of parameter img_path is illegal.')
                # Process the prompt
                text = tokenizer([prompt]).to(device=device, non_blocking=True)
                # Calculate the HPS
                with torch.cuda.amp.autocast():
                    outputs = model(image, text)
                    image_features, text_features = outputs["image_features"], outputs["text_features"]
                    logits_per_image = image_features @ text_features.T

                    hps_score = torch.diagonal(logits_per_image).cpu().numpy()
            result.append(hps_score[0])
        return result
    elif isinstance(img_path, str):
        # Load your image and prompt
        with torch.no_grad():
            # Process the image
            image = preprocess_val(Image.open(img_path)).unsqueeze(0).to(device=device, non_blocking=True)
            # Process the prompt
            text = tokenizer([prompt]).to(device=device, non_blocking=True)
            # Calculate the HPS
            with torch.cuda.amp.autocast():
                outputs = model(image, text)
                image_features, text_features = outputs["image_features"], outputs["text_features"]
                logits_per_image = image_features @ text_features.T

                hps_score = torch.diagonal(logits_per_image).cpu().numpy()
        return [hps_score[0]]
    elif isinstance(img_path, Image.Image):
        # Load your image and prompt
        with torch.no_grad():
            # Process the image
            image = preprocess_val(img_path).unsqueeze(0).to(device=device, non_blocking=True)
            # Process the prompt
            text = tokenizer([prompt]).to(device=device, non_blocking=True)
            # Calculate the HPS
            with torch.cuda.amp.autocast():
                outputs = model(image, text)
                image_features, text_features = outputs["image_features"], outputs["text_features"]
                logits_per_image = image_features @ text_features.T

                hps_score = torch.diagonal(logits_per_image).cpu().numpy()
        return [hps_score[0]]
    else:
        raise TypeError('The type of parameter img_path is illegal.')


if __name__ == '__main__':

    # image_path = 'data/test/dog.png'
    # imgs_path = ["data/test/dog.png",
    #              "data/test/building.png",
    #              "data/test/PAhash_black swan.jpg",
    #              "data/test/cat.png",
    #              "data/test/plane1.png",
    #              "data/test/plane2.jpg",
    #              "data/test/TMCIH_bubble.jpg",
    #              "data/test/plane.jpg"]

    def create_histogram(data):
        interval_counts = [0] * 12  # 初始化每个区间的计数为0
        for num in data:
            if 0.20 <= num <= 0.32:
                index = int((num - 0.20) // 0.01)  # 确定数字所在区间的索引
                interval_counts[index] += 1

        intervals = [(i * 0.01 + 0.205) for i in range(12)]  # 设置区间中间的数值
        plt.bar(intervals, interval_counts[:12], width=0.008)  # 调整柱状图的宽度
        plt.xlabel('HPS_v2 score')
        plt.ylabel('Number of Pictures')
        # plt.title('Distribution of Numbers in Intervals')

        plt.xticks([(intervals[i] + intervals[i + 1]) / 2 for i in range(len(intervals) - 1)],
                   [f'{(intervals[i] + intervals[i + 1]) / 2:.2f}' for i in
                    range(len(intervals) - 1)])  # 设置 x 轴刻度和标签为区间中点

        plt.savefig('generated_fake/HPS_different.svg', format='svg')
        plt.show()

    # prompt = ['bridge',
    #           'candle',
    #           'cock',
    #           'crocodile',
    #           'digital clock',
    #           'dog',
    #           'shark',
    #           'sofa',
    #           'train',
    #           'zebra'
    #           ]
    prompt = ['clock',
              'duck',
              'plane',
              'bird',
              'plate',
              'pizza',
              'ship',
              'lemon',
              'kite',
              'menu'
              ]
    folder_path = ['data/test_HPSv2_bridge',
                   'data/test_HPSv2_candle',
                   'data/test_HPSv2_cock',
                   'data/test_HPSv2_crocodile',
                   'data/test_HPSv2_digital clock',
                   'data/test_HPSv2_dog',
                   'data/test_HPSv2_shark',
                   'data/test_HPSv2_sofa',
                   'data/test_HPSv2_train',
                   'data/test_HPSv2_zebra',
                   ]

    image_name_list = []
    hps = []
    checkpoint = 'pre_train/HPSv2/HPS_v2_compressed.pt'
    for i in range(10):
        print(f'testing image {i+1}...')
        prompt_now = prompt[i]
        folder_path_now = folder_path[i]

        for filename in os.listdir(folder_path_now):
            image_path = os.path.join(folder_path_now, filename)
            image_name_list.append(image_path)

        hps_score = score(image_name_list, prompt_now, checkpoint)
        hps.extend(hps_score)
        image_name_list = []

    create_histogram(hps)

    print('HPSv2 score:', hps)
