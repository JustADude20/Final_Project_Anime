# Data attribution and license notice

This project uses **Anime Dataset 2023**, by **Sajid** (Kaggle user `dbdmobile`), version 5, updated 28 July 2023, accessed 2 December 2026.

- Dataset: https://www.kaggle.com/datasets/dbdmobile/myanimelist-dataset
- Original catalog file: `raw/anime-dataset-2023.csv`
- Original creator's collection code and description: https://github.com/Sajid030/anime_dataset_generator
- Source records are MyAnimeList catalog metadata collected through Jikan, according to the creator's README.
- Kaggle's metadata states: **Database: Open Database, Contents: Database Contents**.
- Database license: Open Database License (ODbL) 1.0, https://opendatacommons.org/licenses/odbl/1-0/
- Contents license: Database Contents License (DbCL) 1.0, https://opendatacommons.org/licenses/dbcl/1-0/

This database is made available under the Open Database License: https://opendatacommons.org/licenses/odbl/1-0/. Any rights in individual contents of the database are licensed under the Database Contents License: https://opendatacommons.org/licenses/dbcl/1-0/.

The original CSV is bundled without modification. Derived record tables in `results/`, including predictions, assignments, and projections, retain this database attribution and are made available under ODbL 1.0, with contents under DbCL 1.0. The report and visualizations use information from Anime Dataset 2023, made available under ODbL 1.0. The Python scripts document the transformations needed to recreate the derived database from the original snapshot. The creator's separate code license is not used as the data license.

SHA-256 of the original CSV:
`60fbcd6772f0bdad1bad1824486a6a87d0df1e69a6323f8d9eca6c8bc7218115`

No anime artwork, video, user profile data, or individual rating histories are downloaded by this project. The catalog CSV contains source image links and synopsis text, which are not used as predictors. Ratings in this project are historical snapshot values, not current ratings.
