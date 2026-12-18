# Run the project on Kaggle

1. In Kaggle, create a private dataset named `hindi-ner-project` and upload the latest `hindi-ner-kaggle-upload.zip`. Keep the folder structure intact. You can create the dataset from the Kaggle Datasets page using **New Dataset**.
2. Create a Kaggle Notebook and add that dataset under **Add Input**.
3. Open `Hindi_NER_Assessment_Kaggle.ipynb` locally and import it into Kaggle, or copy its cells into a new notebook.
4. In Notebook settings, enable Internet and select a GPU accelerator. Run all cells. The notebook pins `datasets==3.6.0` because Naamapadam currently uses a legacy dataset loading script, copies the input to writable storage, then starts the pipeline.
5. Download `/kaggle/working/outputs` from the notebook output, or save it as a Kaggle dataset. It contains predictions and training artifacts.

The notebook uses one visible GPU device, which is enough for the 0.5B LoRA run. It does not publish anything to Hugging Face. Check that Internet is enabled for downloading the model and dataset. Kaggle GPU quota is account-specific; check the quota panel before launching long runs.

If you already ran an older notebook and PEFT reports an incompatible `torchao` version, run `%pip uninstall -y torchao`, then rerun the training cell. This project uses ordinary LoRA and does not need torchao.
