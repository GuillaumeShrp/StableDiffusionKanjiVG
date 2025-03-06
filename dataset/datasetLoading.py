import os
import json
from PIL import Image
import datasets

class KanjiDataset(datasets.GeneratorBasedBuilder):
    def _info(self):
        return datasets.DatasetInfo(
            description="Kanji dataset with images and meanings",
            features=datasets.Features({
                "image": datasets.Image(),
                "text": datasets.Value("string")
            }),
            supervised_keys=("image", "text")
        )

    def _split_generators(self, dl_manager):
        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                gen_kwargs={
                    "data_dir": self.config.data_dir
                }
            )
        ]

    def _generate_examples(self, data_dir):
        image_dir = os.path.join(data_dir, "kanji_png")
        meaning_file = os.path.join(data_dir, "kanji_meaning.json")
        
        with open(meaning_file, 'r', encoding='utf-8') as f:
            meanings = json.load(f)
            
        # Convert meanings list to dictionary for faster lookup
        meanings_dict = {item["kanji_ucs_png"]: item["meaning"] for item in meanings}
        
        for image_file in os.listdir(image_dir):
            if image_file.endswith(".png"):
                kanji_id = os.path.splitext(image_file)[0]
                image_path = os.path.join(image_dir, image_file)
                meaning = meanings_dict.get(kanji_id+".png", "Unknown")
                
                yield kanji_id, {
                    "image": image_path,
                    "text": meaning
                }