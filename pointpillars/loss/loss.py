import pdb
import torch
import torch.nn as nn
import torch.nn.functional as F


class Loss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, beta=1/9, cls_w=1.0, reg_w=2.0, dir_w=0.2):
        super().__init__()
        self.alpha = 0.25
        self.gamma = 2.0
        self.cls_w = cls_w
        self.reg_w = reg_w
        self.dir_w = dir_w
        self.smooth_l1_loss = nn.SmoothL1Loss(reduction='none',
                                              beta=beta)
        self.dir_cls = nn.CrossEntropyLoss()
        
    def forward(self,
                bbox_cls_pred,
                box_pred,
                bbox_dir_cls_pred,
                batched_labels,
                num_cls_pos,
                batched_bbox_reg,
                batched_dir_labels):
        nclasses = bbox_cls_pred.size(1)
        # @Wheeler 调用one_hot把类别标签处理成向量
        batched_labels = F.one_hot(batched_labels, nclasses + 1)[:, :nclasses].float() # @Wheeler 最后一列是背景类，不需要
        
        # @Wheeler focal loss的计算是使用sigmoid处理每一个类别，每个类别（是/不是）独立计算BCE（前景类/背景类），而不是用softmax来处理所有类别
        bbox_cls_pred_sigmoid = torch.sigmoid(bbox_cls_pred)
        weights = self.alpha * (1-bbox_cls_pred_sigmoid).pow(self.gamma) * batched_labels + \
                  (1 - self.alpha) * bbox_cls_pred_sigmoid.pow(self.gamma) * (1 - batched_labels) # (n,3)
        cls_loss = F.binary_cross_entropy(bbox_cls_pred_sigmoid, batched_labels, reduction='none') 
        # @Wheeler 如果之前没有显式的计算过sigmoid，则使用F.binary_cross_entropy_with_logits
        cls_loss = cls_loss * weights
        cls_loss = cls_loss.sum() / num_cls_pos
        # 2. regression loss
        reg_loss = self.smooth_l1_loss(bbox_pred, batched_bbox_reg)
        reg_loss = reg_loss.sum() / reg_loss.size(0)
        # 3. direction cls loss
        dir_cls_loss = self.dir_cls(bbox_dir_cls_pred, batched_dir_labels)
        # 4. total loss
        total_loss = self.cls_w * cls_loss + self.reg_w * reg_loss + self.dir_w * dir_cls_loss
        
        loss_dict={'cls_loss': cls_loss, 
                   'reg_loss': reg_loss,
                   'dir_cls_loss': dir_cls_loss,
                   'total_loss': total_loss}
        return loss_dict