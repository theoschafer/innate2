# Push innate2 to GitHub

Your repo is initialized and the first commit is done. Follow these steps to push to your personal GitHub.

## 1. Create a new repository on GitHub

1. Go to **https://github.com/new**
2. Sign in with your personal account if needed.
3. Set **Repository name** (e.g. `innate2`).
4. Choose **Private** or **Public**.
5. Do **not** check "Add a README" or "Add .gitignore" (you already have them).
6. Click **Create repository**.

## 2. Connect GitHub (SSH or HTTPS)

You have SSH keys at `~/.ssh/id_ed25519.pub` and `~/.ssh/id_rsa.pub`.

- **If your GitHub account already has one of these SSH keys:** use the **SSH** URL when adding the remote (step 3).
- **If not:** either add one key in GitHub → Settings → SSH and GPG keys, or use the **HTTPS** URL and sign in when pushing.

## 3. Add remote and push

In the terminal, from the `innate2` folder, run (replace `YOUR_USERNAME` with your GitHub username and `innate2` with the repo name if different):

**Using SSH (recommended):**
```bash
cd /Users/theo/Documents/innate2
git remote add origin git@github.com:YOUR_USERNAME/innate2.git
git branch -M main
git push -u origin main
```

**Using HTTPS:**
```bash
cd /Users/theo/Documents/innate2
git remote add origin https://github.com/YOUR_USERNAME/innate2.git
git branch -M main
git push -u origin main
```

GitHub will show the exact URL on the new repo page after you create it; you can copy the "SSH" or "HTTPS" link from there.

## 4. Optional: set Git user email

If you haven’t set your email for commits:

```bash
git config --global user.email "your-email@example.com"
```

Then later commits will use this email on GitHub.
