# GitHub Guide for This Project

## 1. Create the repository
1. Sign in at https://github.com and click **New repository**.
2. Name it (for example `diabetes-risk-awareness`), choose **Public** or **Private** as your instructor requires, and do **not** tick "Add a README" (this project already has one).
3. Click **Create repository**.

## 2. Upload the project (first time)
Unzip the project, open a terminal inside the folder, then run:

```bash
git init
git branch -M main
git add .
git commit -m "Initial commit: project structure, notebook and documentation"
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```

If you do not want to use the terminal, you can also drag and drop the files on the repository page using **Add file > Upload files**.

## 3. Team workflow (the assignment asks for real, visible teamwork)
The course requires **at least 12 meaningful commits across the team**, commits from **every member**, and use of branches or issues. Your history must show real work done over time.

1. Add teammates: **Settings > Collaborators**.
2. Each member clones the repository:
   ```bash
   git clone https://github.com/<your-username>/<repo-name>.git
   ```
3. Work on a branch for your own task:
   ```bash
   git checkout -b feature/eda-charts
   # ...make real changes...
   git add .
   git commit -m "Improve EDA chart labels and add interpretation notes"
   git push -u origin feature/eda-charts
   ```
4. Open a **Pull Request** on GitHub, ask a teammate to review it, then merge.
5. Track tasks with **Issues** (for example "Write Milestone 2 audit", "Add edge-case tests").

### Examples of good commit messages
- `Add dataset audit and data dictionary`
- `Fix crash when Age is passed as text`
- `Tune decision threshold on validation set`
- `Update README with final test results`

## 4. Before you push, check
- [ ] No private data, passwords or API keys are in any file.
- [ ] The raw dataset is not committed (the `.gitignore` already blocks `*.csv` outside `results/`).
- [ ] The notebook runs from top to bottom without errors.
- [ ] README placeholders (team names, licence, access date, repository link) are filled in.
- [ ] After you re-run the notebook in Colab, replace the files in `figures/` and `results/` with your own outputs, and update the numbers in README Section 9 and the report if they differ.
- [ ] Optionally download the executed notebook from Colab (**File > Download > .ipynb**) and commit it, so GitHub shows the outputs.
