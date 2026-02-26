import os
import copy
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision.utils import save_image
import matplotlib.pyplot as plt

from utils import Utils
from data import DIV2kDataset, DIV2KValDataset 
from diffusion import GaussianDiffusion

class DiffTrainer(Utils):
    def __init__(self):
        super().__init__()
        self.train_loss_history = [] 
        self.valid_loss_history = [] 

    def _setup_exec_env(self, virtual_device, ngpus_per_node, settings):
        settings['virtual_device'] = virtual_device 
        settings['master'] = (virtual_device == 0 or virtual_device == "mps")
        settings['device'] = virtual_device
        
        net = settings['model'](*settings['args'], steps=settings['steps'])
        net = GaussianDiffusion(net, steps=settings['steps'], sample_steps=settings['sample_steps'])

        settings['net'] = self.define_model(
            net=net, ngpus_per_node=ngpus_per_node, virtual_device=0,
            device=settings['device'], master=settings['master'], mgpu=settings['mgpu'],
            addr=settings['addr'], port=settings['port']
        )

        settings['ema_net'] = copy.deepcopy(net).to(settings['device'])
        settings['upsample'] = nn.Upsample(scale_factor=4.0, mode='bicubic').to(settings['device'])

        for k, v in settings.items():
            setattr(self, k, v)

    def _setup_train_env(self):
        train_dataset = DIV2kDataset(self.div2k_train_lr_path, self.div2k_train_hr_path, self.crop_size)
        self.train_dataloader = DataLoader(train_dataset, batch_size=self.train_batch_size, num_workers=self.workers, shuffle=True, pin_memory=True)

        self.optimizer = optim.Adam(self.net.parameters(), lr=self.lr)
        self.iter_per_epoch = len(self.train_dataloader)
        self.epochs = (self.iters + self.iter_per_epoch - 1) // self.iter_per_epoch
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=self.epochs*self.iter_per_epoch, eta_min=1e-7)

        self.valid_dataset = DIV2KValDataset(self.div2k_test_lr_path, self.div2k_test_hr_path, self.crop_size)
        self.valid_dataloader = DataLoader(self.valid_dataset, batch_size=self.eval_batch_size, num_workers=self.workers, shuffle=False)

        generator = torch.Generator().manual_seed(2147483647)
        self.sample_x_T = torch.randn((len(self.report_img_idxs), 3, self.crop_size*4, self.crop_size*4), generator=generator).to(self.device)

    def setup_and_train(self, virtual_device, ngpus_per_node, settings, resume):
        for k, v in settings.items(): 
            setattr(self, k, v)
        
        self.report_img_idxs = settings.get('report_img_idx', []) #
        
        self._setup_exec_env(virtual_device, ngpus_per_node, settings)
        self._setup_train_env()
        self._train_network(resume)

    def _train_network(self, resume):
        epoch = self._load_train_env(resume)
        pbar = tqdm(total=self.epochs, desc=f'[Train]', smoothing=1.0)
        if epoch > 0: pbar.update(epoch)

        while epoch < self.epochs:
            t_loss = self._train(epoch)
            v_loss, img, lbl, sample = self._valid(epoch)
            
            self.train_loss_history.append(t_loss)
            self.valid_loss_history.append(v_loss)

            if self.master:
                # 检查是否到达保存周期 (每 report_img_per 个 Epoch)
                if (epoch + 1) % self.report_img_per == 0:
                    # 1. 更新通用恢复断点 (last.pt)
                    self._store_train_env(epoch)
                    
                    # 2. 保存独立快照 (checkpoint_epoch_X.pt)
                    spec_path = os.path.join(self.point_path, f'checkpoint_epoch_{epoch+1}.pt')
                    self._save_specific_checkpoint(epoch, spec_path)
                    
                    # 3. 保存本地可视化日志
                    self._save_logs_locally(epoch, img, lbl, sample)
                    print(f"\n[SAVE] Epoch {epoch+1}: Checkpoint and Results saved.")
                
            epoch += 1
            pbar.update(1)
        pbar.close()

    def _train(self, epoch):
        self.net.train()
        t_loss_tot = 0.0
        for img, lbl in tqdm(self.train_dataloader, desc=f'Epoch {epoch+1} [Train]', leave=False):
            self.optimizer.zero_grad()
            img = torch.clip(self.upsample(img.to(self.device)), 0.0, 1.0)
            lbl = lbl.to(self.device)
            t_loss = self.net(lbl, img)
            t_loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1)
            self.optimizer.step()
            self.scheduler.step() 
            t_loss_tot += t_loss.item()
            self.exec_ema(self.net, self.ema_net)        
        return t_loss_tot / len(self.train_dataloader)

    def _valid(self, epoch):
        self.net.eval(); self.ema_net.eval()
        v_loss_tot = 0.0
        with torch.no_grad():
            for img, lbl in self.valid_dataloader:
                img = torch.clip(self.upsample(img.to(self.device)), 0.0, 1.0)
                lbl = lbl.to(self.device)
                v_loss = self.ema_net(lbl, img)
                v_loss_tot += v_loss.item()
            v_loss_avg = v_loss_tot / len(self.valid_dataloader)
            
            if (epoch + 1) % self.report_img_per == 0:
                img, lbl, sample = self._sample_img(self.valid_dataset, random_sample=False)
                return v_loss_avg, img, lbl, sample
        return v_loss_avg, None, None, None

    def _save_logs_locally(self, epoch, img, lbl, sample):
        # 保存 Loss 曲线
        plt.figure(figsize=(10, 5))
        plt.plot(self.train_loss_history, label='Train Loss')
        plt.plot(self.valid_loss_history, label='Valid Loss')
        plt.title(f'Loss (Epoch {epoch+1})')
        plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend(); plt.grid(True)
        plt.savefig(os.path.join(self.log_path, 'loss_curve.png'))
        plt.close()

        # 保存拼接图
        if sample is not None:
            comparison = torch.cat([img, sample, lbl], dim=3) 
            save_path = os.path.join(self.log_path, f'epoch_{epoch+1}_result.png')
            save_image(comparison, save_path, nrow=1, normalize=False)

    def _sample_img(self, dataloader, random_sample):
        imgs, lbls = [], []
        for idx in self.report_img_idxs:
            img, lbl = dataloader.__getitem__(idx)
            imgs.append(img); lbls.append(lbl)
        img = torch.stack(imgs).to(self.device)
        lbl = torch.stack(lbls).to(self.device)
        img = torch.clip(self.upsample(img), 0.0, 1.0)
        x_T = torch.randn_like(img).to(self.device) if random_sample else self.sample_x_T
        sample = self.ema_net.sample(x_T, img)
        return img, lbl, sample

    def _load_train_env(self, resume):
        if resume:
            states = self.get_states(self.point_path)
            if states:
                self.load_model(self.net, states['net'])
                self.load_model(self.ema_net, states['ema_net'])
                self.optimizer.load_state_dict(states['optimizer'])
                self.scheduler.load_state_dict(states['scheduler'])
                return states['epoch']
        return 0

    def _store_train_env(self, epoch):
        """保存常规恢复断点"""
        last_path, old_path = self._gen_path(self.point_path)
        states = self._get_save_dict(epoch)
        if os.path.exists(old_path): os.remove(old_path)
        if os.path.exists(last_path): os.rename(last_path, old_path)
        torch.save(states, last_path)

    def _save_specific_checkpoint(self, epoch, path):
        """保存特定 Epoch 快照"""
        states = self._get_save_dict(epoch)
        torch.save(states, path)

    def _get_save_dict(self, epoch):
        return {
            'net': self.net.state_dict(),
            'ema_net': self.ema_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'epoch': epoch + 1,
        }