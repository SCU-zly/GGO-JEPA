#！/bin/bash 

clear
export CUDA_VISIBLE_DEVICES=0
pre_model='/home/data2/zly/ggo_inf/forward_resnet50_AUCH.ckpt'
# pre_model='/data/zly/DeepGGO/saved_models/forward_resnet50_32_aug2_O_no_under_AUCH_clt0_alp_001_lambda_1_0_HM_Sen/size_32/resnet_50/001.ckpt'
# pre_model='/data/zly/DeepGGO/saved_models/forward_resnet50_32_aug2_O_no_under_AUCH_clt0_alp_001_lambda_1_0_712/size_32/resnet_50/019.ckpt'
# pre_model='/data/zly/DeepGGO/saved_models/Class_densenet121_32_aug2_O_no_under_AUCH_clt0_alp_001_lambda_1_0/size_32/densenet_121/000.ckpt'
# pre_model='/data/zly/DeepGGO/saved_models/Class_vit_32_aug2_O_no_under_AUCH_clt0_alp_001_lambda_1_0/size_32/vit_8/0'${num}'.ckpt'
# pre_model='/data/zly/DeepGGO/saved_models/2forward_resnet50_32_aug2_O_no_under_AUCH_clt0_alp_001_lambda_1_0_HM_Sen/size_32/resnet_50/114.ckpt'

python Test_Class.py --model 'resnet' --sample_size 32 --n_classes 1 \
 --sample_duration 16 --model_depth 50 \
 --clt 0 --model_path $pre_model --th 0.63



