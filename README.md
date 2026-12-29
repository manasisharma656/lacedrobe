# Lacedrobe (in progress)

*From saved pins to your wardrobe.*

Lacedrobe finds the clothes and accessories in an outfit picture, shows look-alike products and gives shopping search links.

## How it works

1. A pretrained detector (YOLOS-Fashionpedia) finds and crops each item.
2. FashionSigLIP turns each crop into an embedding, a list of numbers describing how it looks.
3. The most similar catalogue products vote on the item type.
4. The five closest products of that type are returned, using cosine similarity.
5. Each item gets search links for Google Shopping, Amazon, Myntra, Ajio and Flipkart.

The models run on your own computer. No paid AI service is used.

## Features

- Search over a cleaned catalogue of about 40,000 fashion products
- Women and Men options
- Removes duplicate boxes and unlikely detections
- Website with a pin board and a results view for each pin
- API with file size limits and error messages

## Built with

Python, FastAPI, PyTorch, Hugging Face Transformers, OpenCLIP, NumPy, pandas, HTML, CSS and JavaScript.

## Run it

Tested on a Mac with Python 3.11.

1. Install the libraries:

   ```bash
   pip install -r requirements.txt
   ```

2. Download [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) and unzip it into `data/fashion`, so that `data/fashion/styles.csv` exists.

3. Prepare the catalogue and build the index (once):

   ```bash
   python prepare_catalogue.py
   python build_index.py
   ```

4. Make a folder for sample pictures, then add a few outfit pictures to it:

   ```bash
   mkdir -p static/demo_pins
   ```

5. Start the server:

   ```bash
   uvicorn main:app
   ```

6. Open http://127.0.0.1:8000/app for the website, or http://127.0.0.1:8000/docs to try the API.

The AI models download automatically the first time.

## Current limits

- The Pinterest board connection is not built yet. The website shows sample pictures.
- Some items are missed or wrongly identified, especially in dark or busy pictures.
- Small jewellery is often not detected.
- Catalogue products are for visual comparison and cannot be bought directly. The shop links run a search.
- Catalogue pictures are low resolution.

## Next

- Connect Pinterest boards through the official API
- Improve detection of jackets and jewellery
- Use sharper catalogue pictures

## Privacy policy

Last updated: 29 December 2026

Lacedrobe is a personal, non-commercial learning project. It runs on the developer's own computer and is currently used only by the developer. It is not affiliated with or endorsed by Pinterest.

**What it will access.** When the Pinterest connection is added, Lacedrobe will ask for read-only access to your boards and Pins, only to show the Pins on the board you choose and find similar products. It will not create, edit or delete anything, and it will never see your Pinterest password.

**How it is used.** Pictures are analysed by AI models on the same computer. They are not sent to an outside AI service and are not used to train any model.

**What is stored.** Lacedrobe keeps no database of your boards, Pins or pictures. Information is held only while it is being processed. The Pinterest access token is kept only while the app is running.

**Sharing.** Lacedrobe does not sell or share your Pinterest information, and has no advertising, analytics or tracking cookies. If you click a shop link, a short product description is sent to that shop as a search. The website loads fonts from Google Fonts, so Google receives your IP address.

**Removing access.** You can remove Lacedrobe's access at any time in your Pinterest settings. Closing the app clears what it was holding.

**Contact.** manasisharma6506@gmail.com

## Credits

- Catalogue: Fashion Product Images Dataset by Param Aggarwal (Kaggle). The images are not included in this repository.
- Item detection: [valentinafeve/yolos-fashionpedia](https://huggingface.co/valentinafeve/yolos-fashionpedia)
- Matching: [Marqo FashionSigLIP](https://huggingface.co/Marqo/marqo-fashionSigLIP)

Images and video belong to their respective owners.