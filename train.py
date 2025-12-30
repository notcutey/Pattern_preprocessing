import torch
import numpy as np
from tqdm import tqdm
from evaluate import evaluate_multilabel_classification
from utils.printer import Printer


def train_early(model,              # model
                optimizer,          # optimizer
                loss_fn,            # loss function(criterion)
                scheduler,          #
                train_loader,
                val_loader,
                patterns,
                epochs,
                patience,
                device,
                output_path
                ):

    model.to(device)  # 모델을 지정된 장치로 이동

    criterion = loss_fn.to(device)

    # 최적 검증 지표 값 초기화
    # best_val_weighted_avg_f1 = 0
    best_val_micro_f1 = 0
    best_val_pr_auc = 0
    best_model = None
    best_epoch = 0
    no_improvement_count = 0  # 조기 중지를 위한 개선 없음 카운트 초기화

    # --- Training Process
    for epoch in range(1, epochs + 1):  # 에포크 반복
        model.train()  # 모델을 훈련 모드로 설정
        train_loss = []
        for imgs, labels, _ in tqdm(iter(train_loader)):
            imgs = imgs.float().to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            output = model(imgs)
            loss = criterion(output, labels)

            loss.backward()
            optimizer.step()

            train_loss.append(loss.item())

        # --- Validation Process
        _val_loss, _val_acc = validation(model, criterion, val_loader, device)
        _train_loss = np.mean(train_loss)  # 훈련 손실 평균 계산

        # 평가 함수 호출하여 다양한 평가 지표 계산
        macro_f1, micro_f1, weighted_avg_f1, accuracy, pr_auc, reports = evaluate_multilabel_classification(model, val_loader,
                                                                                                            device, patterns)
        # 에포크별 성능 출력
        print(f'Epoch [{epoch}], Train Loss : [{_train_loss:.5f}] Val Loss : [{_val_loss:.5f}] Val ACC : [{_val_acc:.5f}]')
        print(f'Macro-F1: {macro_f1:.5f}, Micro-F1: {micro_f1:.5f}, weighted-avg-F1: {weighted_avg_f1:.5f}, Accuracy: {accuracy:.5f}, PRAUC: {pr_auc:.5f}')

        # 스케줄러 업데이트 (검증 손실 기반)
        if scheduler is not None:
            scheduler.step(_val_loss)

        # 최적 검증 성능 갱신 시 모델 저장 및 카운트 초기화
        if micro_f1 > best_val_micro_f1:
            best_val_micro_f1 = micro_f1
            best_val_pr_auc = pr_auc
            best_model = model
            best_epoch = epoch
            no_improvement_count = 0  # 개선 없음 카운트 초기화
            print('best model found!')

            # Save metrics, reports
            Printer.print_metrics(['macro_f1', 'micro_f1', 'weighted_avg_f1', 'accuracy', 'pr_auc'],
                                         [macro_f1, micro_f1, weighted_avg_f1, accuracy, pr_auc],
                                         f'{output_path}/training_results.txt')
            Printer.print_classification_report(reports, f'{output_path}/reports.txt')

            # Save models
            torch.save(best_model.state_dict(), f'{output_path}/best-model.pt')
        else:
            no_improvement_count += 1  # 개선 없음 카운트 증가

        # 개선 없음 카운트가 인내치 이상이면 조기 중지
        if no_improvement_count >= patience:
            print(f'Early stopping after {patience} epochs of no improvement.')
            break

    # 최적 성능 출력
    print('best micro-F1 :', best_val_micro_f1,
          ', best PRAUC: ', best_val_pr_auc,
          ', best epoch : ', best_epoch)

    return best_model


def validation(model, criterion, val_loader, device):
    model.eval()  # 모델을 평가 모드로 설정
    val_loss = []
    val_acc = []
    with torch.no_grad():  # 기울기 계산 비활성화
        for imgs, labels, _ in tqdm(iter(val_loader)):  # 검증 데이터 로더에서 배치 반복
            imgs = imgs.float().to(device)  # 이미지 데이터를 장치로 이동
            labels = labels.to(device)  # 레이블 데이터를 장치로 이동

            probs = model(imgs)  # 모델의 출력 계산

            loss = criterion(probs, labels)  # 손실 계산

            # 출력 및 레이블을 CPU로 이동 후 넘파이 배열로 변환
            probs = probs.cpu().detach().numpy()
            labels = labels.cpu().detach().numpy()
            preds = probs > 0.5  # 임계값을 기준으로 이진화
            batch_acc = (labels == preds).mean()  # 배치 정확도 계산

            val_acc.append(batch_acc)  # 배치 정확도 기록
            val_loss.append(loss.item())  # 배치 손실 기록

        _val_loss = np.mean(val_loss)  # 검증 손실 평균 계산
        _val_acc = np.mean(val_acc)  # 검증 정확도 평균 계산

    return _val_loss, _val_acc  # 검증 손실 및 정확도 반환


