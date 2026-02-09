<h1 align="center">
Token-Level LLM Collaboration via FusionRoute
</h1>


<p align="center">
<img src="teaser.jpg" width="520">
</p>


We propose a token-level routing framework that dynamically combines multiple language models during generation.  

Instead of merging models in parameter space or response space, FusionRoute collaborates *at the token level* using a router. Moreover, it adds router logits to the final response to make it more robust.



## Experiments

Install the environment:

```bash
conda create -n fusionroute python=3.10
conda activate fusionroute
cd code
pip install -r requirements.txt
```

Before training, you need to build your dataset and change the data processing part in the code to your dataset.

Run the SFT phase (remember to change the output directory):
```bash 
bash train_sft_llama3.sh
```


After SFT phase, you can run the CDPO phase (change your router model address to your router address after SFT):
```bash 
bash train_dpo_llama3_mix.sh
```

To generate the new response, you can use 
```bash 
bash run_llama3.sh
```

If you find this project useful, please consider citing our work:

```bibtex
@article{xiong2026token,
  title={Token-Level LLM Collaboration via FusionRoute},
  author={Xiong, Nuoya and Zhou, Yuhang and Zeng, Hanqing and Chen, Zhaorun and Huang, Furong and Bi, Shuchao and Zhang, Lizhu and Zhao, Zhuokai},
  journal={arXiv preprint arXiv:2601.05106},
  year={2026}
}
```




