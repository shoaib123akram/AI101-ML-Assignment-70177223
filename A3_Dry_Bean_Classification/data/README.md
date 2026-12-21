# Dry Bean data

M. Koklu and I. A. Ozkan (2020). [UCI Dry Bean, ID 602](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset). [DOI](https://doi.org/10.24432/C50S4B) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The notebook downloads the [official ZIP](https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip) in memory and reads DryBeanDataset/Dry_Bean_Dataset.arff. For offline use, extract the ARFF outside this folder and set BEAN_ARFF to its absolute path before starting Jupyter. The ARFF SHA-256 for this run was `b2a4a76a2aedfb8ed415adfc1bfc70b5f202cb00cb72e500766e364c14834014`.

The transfer ended after the full ARFF member arrived. Its decompressed CRC-32 matched the archive header. The notebook used this local ARFF. It preserves UCI spellings including AspectRation. SciPy loads numeric values as floats. The source contains 13,611 rows, 16 measurements and the Class field. No values were missing. Removing 68 extra Horoz copies left 13,543 distinct observations. Training, validation and test contain 9,480, 2,031 and 2,032 rows.

No source dataset is redistributed. Derived statistics and charts credit the same dataset.
