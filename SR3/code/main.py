import os
import sys
import torch
from train import DiffTrainer
from model import UNet

if __name__ == '__main__': 
    trainer = DiffTrainer()
    settings = dict()
    
    # --- 1. 训练参数 ---
    settings['steps'] = 2000 
    settings['sample_steps'] = 100 
    settings['iters'] = 500000 
    settings['lr'] = 1e-6 
    settings['train_batch_size'] = 2 
    settings['eval_batch_size'] = 2
    settings['workers'] = 0 
    settings['report_img_idx'] = [0, 5, 10] 
    settings['report_img_per'] = 5  # 每 5 个 Epoch 保存图片并创建独立 Checkpoint
    settings['crop_size'] = 64

    # --- 2. 路径设置 ---
    dataset_base = './datasets/DIV2K' 
    settings['div2k_train_lr_path'] = os.path.join(dataset_base, 'DIV2K_train_LR_bicubic/X4')
    settings['div2k_train_hr_path'] = os.path.join(dataset_base, 'DIV2K_train_HR')
    settings['div2k_test_lr_path']  = os.path.join(dataset_base, 'DIV2K_valid_LR_bicubic/X4')
    settings['div2k_test_hr_path']  = os.path.join(dataset_base, 'DIV2K_valid_HR')
    
    settings['point_path'] = os.path.join(os.getcwd(), 'checkpoints')
    settings['log_path']   = os.path.join(os.getcwd(), 'logs')
    settings['states_path'] = os.path.join(os.getcwd(), 'states')
    
    # 填充必要键值防止 KeyError
    settings['flickr2k_train_lr_path'] = ''
    settings['flickr2k_train_hr_path'] = ''
    settings['flickr2k_test_lr_path']  = ''
    settings['flickr2k_test_hr_path']  = ''
    settings['mgpu'] = False
    settings['addr'] = '127.0.0.1'
    settings['port'] = '12345'
    settings['user_set_devices'] = None
    settings['model'] = UNet
    settings['args']  = (64,) 

    # --- 3. 自动断点检测 ---
    last_checkpoint = os.path.join(settings['point_path'], 'last.pt')
    if os.path.exists(last_checkpoint):
        resume = True
        print(f"--- [INFO] Found existing checkpoint: {last_checkpoint}. Resuming... ---")
    else:
        resume = '-r' in sys.argv 
        print("--- [INFO] No checkpoint found. Starting fresh. ---")

    # --- 4. 设备检测与启动 ---
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"--- Running on Device: {device.upper()} ---")

    for p in [settings['log_path'], settings['point_path'], settings['states_path']]:
        os.makedirs(p, exist_ok=True)

    test = '-t' in sys.argv
    if not test:
        trainer.setup_and_train(device, ngpus_per_node=1, settings=settings, resume=resume)
    
    trainer.setup_and_test(device, ngpus_per_node=1, settings=settings, resume=resume)