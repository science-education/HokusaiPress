from PIL import Image

# Pillow 12 registers plugins lazily. Saving an RGB image as .pdf loads only
# the PDF plugin, whose writer then looks up the JPEG encoder that was never
# registered (KeyError: 'JPEG'). Tests that build sample PDFs this way passed
# only when an earlier test had loaded JPEG, so register every plugin up front.
Image.init()
