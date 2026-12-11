# Prepares a fresh Colab machine. Run after Google Drive is mounted.
# Gets the code, the released checkpoint and the validation set.
# Keeps a copy of the big files on Drive so later sessions do not download them again.
import glob, os, shutil, subprocess

REPO = '/content/LipFD'
DRIVE = '/content/drive/MyDrive/lipfd'
FILES = {  # local name -> Google Drive file id from the authors' README
    'ckpt.pth': '1NPAcx0QS8N9v_9qUr-51jBaL9kGDT-cp',
    'val.tar.xz': '1gZjzps5_rbr6CeBqBke8l2Gs8xXx_Ctb',
}


def sh(*cmd):
    print('$', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True)


assert os.path.isdir('/content/drive/MyDrive'), 'Mount Google Drive first'
for d in ['results', 'code', 'files']:
    os.makedirs(f'{DRIVE}/{d}', exist_ok=True)

sh('pip', 'install', '-q', 'gdown', 'ftfy', 'regex', 'setuptools<81')

if not os.path.isdir(REPO):
    sh('git', 'clone', '-q', 'https://github.com/AaronComo/LipFD', REPO)
    sh('git', '-C', REPO, 'checkout', '-q', '3ed140a')

for name, file_id in FILES.items():
    saved = f'{DRIVE}/files/{name}'
    local = f'/content/{name}'
    if os.path.exists(local):
        continue
    if os.path.exists(saved):
        print('copying from Drive:', name, flush=True)
        shutil.copy(saved, local)
    else:
        sh('gdown', '-q', file_id, '-O', local)
        free_gb = shutil.disk_usage('/content/drive/MyDrive').free / 1e9
        if free_gb > os.path.getsize(local) / 1e9 + 1:
            print('saving a copy to Drive:', name, flush=True)
            shutil.copy(local, saved)
        else:
            print(f'NOT saved to Drive, only {free_gb:.1f} GB free:', name)

os.makedirs(f'{REPO}/checkpoints', exist_ok=True)
if not os.path.exists(f'{REPO}/checkpoints/ckpt.pth'):
    os.symlink('/content/ckpt.pth', f'{REPO}/checkpoints/ckpt.pth')

if not glob.glob(f'{REPO}/datasets/val/0_real/*.png'):
    os.makedirs(f'{REPO}/datasets', exist_ok=True)
    print('extracting validation set (a few minutes)', flush=True)
    # the archive has its own top-level val/ folder, so extract into datasets/
    sh('tar', '-xJf', '/content/val.tar.xz', '-C', f'{REPO}/datasets')

n_real = len(glob.glob(f'{REPO}/datasets/val/0_real/*.png'))
n_fake = len(glob.glob(f'{REPO}/datasets/val/1_fake/*.png'))
print('real:', n_real, 'fake:', n_fake)
assert (n_real, n_fake) == (1719, 1687), 'unexpected image counts'
sh('nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader')
sh('python', '-c', 'import torch, torchvision, sklearn, cv2, numpy, sys; '
   'print("python", sys.version.split()[0], "torch", torch.__version__, "torchvision", torchvision.__version__, '
   '"sklearn", sklearn.__version__, "opencv", cv2.__version__, "numpy", numpy.__version__)')
print('SETUP DONE')
