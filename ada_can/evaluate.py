"""
Validation / evaluation for ADA-CAN.

Ported verbatim from self_training_clue/utils_.py::validate. Identical metrics
and prints (including the ' * Acc@1 ... Acc@5 ...' line used by the equivalence
test) to the monolith.
"""
import time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn import metrics
from sklearn.metrics import confusion_matrix

from utils.metric import accuracy, ConfusionMatrix
from utils.meter import AverageMeter


def validate(val_loader, model, args, device, num_classes, threshold=None):
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')

    # switch to evaluate mode
    model.eval()
    confmat = ConfusionMatrix(num_classes)
    y_true = torch.Tensor([])
    y_pred = torch.Tensor([])

    n_pseudo_labels = 0
    n_correct = 0
    n_total = 0

    with torch.no_grad():
        end = time.time()
        for i, (images, target) in enumerate(val_loader):
            images = images.to(device)
            target = target.to(device)

            # compute output
            output = model(images)
            if isinstance(output, (tuple, list)):
                output = output[0]
            loss = F.cross_entropy(output, target)

            confidence, predicted = F.softmax(output.cpu(), dim=1).max(dim=1)

            y_true = torch.cat([y_true, target.cpu()], dim=0)
            y_pred = torch.cat([y_pred, predicted], dim=0)

            # pseudo-label statistics
            if threshold != None:
                th = threshold[predicted]
                mask = (confidence > th).float()
                n_pseudo_labels += mask.sum()
                n_total += len(images)
                pseudo_labels = predicted * mask - (1 - mask)
                n_correct += (pseudo_labels == target.cpu()).float().sum()

            # measure accuracy and record loss
            acc1, acc5 = accuracy(output, target, topk=(1, 5))
            confmat.update(target, output.argmax(1))
            losses.update(loss.item(), images.size(0))
            top1.update(acc1.item(), images.size(0))
            top5.update(acc5.item(), images.size(0))

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

        f1 = metrics.f1_score(y_true, y_pred, average='macro') * 100
        f1_per = metrics.f1_score(y_true, y_pred, average=None) * 100
        recall = metrics.recall_score(y_true, y_pred, average='macro') * 100
        precision = metrics.precision_score(y_true, y_pred, average='macro') * 100
        C2 = confusion_matrix(y_true, y_pred)

        print(' * Acc@1 {top1.avg:.3f} Acc@5 {top5.avg:.3f}'
              .format(top1=top1, top5=top5))
        acc_global, acc_per_class, iu = confmat.compute()
        mean_cls_acc = acc_per_class.mean().item() * 100

        pseudo = {'n_total': n_total, 'n_correct': n_correct, 'n_pseudo_labels': n_pseudo_labels, 'acc': top1.avg, 'threshold': threshold}
        D = {'f1': f1, 'f1_per': f1_per, 'acc_per': np.array(acc_per_class.cpu()) * 100, 'recall': recall, 'precision': precision, 'C2': C2}

    return top1.avg, mean_cls_acc, D, pseudo
