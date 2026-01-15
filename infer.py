import os
import json
import yaml
import argparse
import pandas as pd
import torch
from typing import Dict, List, Any, Optional, Tuple
from PIL import Image
import logging
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
import ray

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@ray.remote
class VLLMWorker:
    """Ray worker for running vLLM inference on a specific GPU."""
    def __init__(self, model_id: str, gpu_id: int):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        self.model = LLM(model_id, trust_remote_code=True)
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True, use_fast=True)
        logger.info(f"Initialized vLLM worker on GPU {gpu_id}")

    def run_inference(self, requests: List[Dict[str, Any]], sampling_params: SamplingParams) -> List[str]:
        outputs = self.model.generate(requests, sampling_params=sampling_params)
        return [output.outputs[0].text for output in outputs]


class VLLMRayInference:
    """Generic model inference pipeline using vLLM and Ray for distributed processing."""

    def __init__(self, config_path: str = "config_gemma3.yaml"):
        """Initialize the inference pipeline from config file."""
        self.config = self._load_config(config_path)
        self.model_id = self.config['model']['model_id']
        self.processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True, use_fast=True)
        self.results = []
        self.workers = []
        self._initialize_workers()

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load and validate configuration from YAML file."""
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            logger.info(f"Configuration loaded from {config_path}")
            return config
        except FileNotFoundError:
            logger.error(f"Config file not found: {config_path}")
            raise
        except yaml.YAMLError as e:
            logger.error(f"Error parsing YAML config: {e}")
            raise

    def _initialize_workers(self):
        """Initialize Ray workers for distributed inference."""
        try:
            ray.init(ignore_reinit_error=True)
            num_gpus = torch.cuda.device_count()
            if num_gpus == 0:
                raise RuntimeError("No GPUs detected. Ray requires GPUs for distributed inference.")

            logger.info(f"Detected {num_gpus} GPUs. Initializing Ray workers...")
            self.workers = [
                VLLMWorker.options(num_gpus=1).remote(self.model_id, gpu_id)
                for gpu_id in range(num_gpus)
            ]
            logger.info(f"Initialized {len(self.workers)} Ray workers.")
        except Exception as e:
            logger.error(f"Error initializing Ray workers: {e}")
            raise

    def _load_data(self) -> pd.DataFrame:
        """Load CSV data and apply sample limit if specified."""
        try:
            input_csv = self.config['data']['input_csv']
            df = pd.read_csv(input_csv)

            num_samples = self.config['data'].get('num_samples')
            if num_samples is not None:
                df = df.head(num_samples)

            logger.info(f"Loaded {len(df)} samples from {input_csv}")
            return df
        except FileNotFoundError:
            logger.error(f"Input CSV not found: {input_csv}")
            raise
        except Exception as e:
            logger.error(f"Error loading CSV: {e}")
            raise

    def _load_data_batch(self, batch_df: pd.DataFrame) -> Tuple[List[Image.Image], List[str], List[str]]:
        """Load images and generate prompts for a batch of samples."""
        images = []
        prompts = []
        image_ids = []

        for idx, (_, row) in enumerate(batch_df.iterrows()):
            image_id = row[self.config['data']['image_column']]
            image = self._load_image(image_id)
            prompt = self._generate_prompt(row)

            images.append(image)
            prompts.append(prompt)
            image_ids.append(image_id)

        return images, prompts, image_ids

    def _load_image(self, image_id: str) -> Optional[Image.Image]:
        """Load image from media directory."""
        try:
            media_dir = self.config['data']['media_dir']
            image_path = os.path.join(media_dir, str(image_id))

            if not os.path.exists(image_path):
                logger.warning(f"Image not found: {image_path}")
                return None

            image = Image.open(image_path).convert('RGB')
            logger.info(f"Loaded image: {image_path}")
            return image
        except Exception as e:
            logger.warning(f"Error loading image {image_id}: {e}")
            return None

    def _generate_prompt(self, row: pd.Series) -> str:
        """Generate prompt by substituting placeholders in template."""
        prompt_template = self.config['task']['prompt_template']
        prompt_columns = self.config['task'].get('prompt_columns', [])

        prompt = prompt_template
        for col in prompt_columns:
            if col in row:
                placeholder = "{{" + col + "}}"
                prompt = prompt.replace(placeholder, str(row[col]))

        return prompt

    def _parse_json_response(self, response_text: str) -> Dict[str, Any]:
        """Parse JSON response from model output."""
        try:
            json_start = response_text.find('{')
            json_end = response_text.rfind('}') + 1

            if json_start != -1 and json_end > json_start:
                json_str = response_text[json_start:json_end]
                parsed = json.loads(json_str)
                return parsed
            else:
                return {"answer": response_text, "reason": ""}
        except json.JSONDecodeError:
            return {"answer": response_text, "reason": ""}

    def _run_inference_batch(self, images: List[Image.Image], prompts: List[str], image_paths: List[str]) -> List[str]:
        """Run batch inference on the model using Ray workers."""
        try:
            requests = []
            valid_indices = []

            for idx, (image, prompt, image_path) in enumerate(zip(images, prompts, image_paths)):
                if image is None:
                    logger.warning(f"Skipping inference for missing image at index {idx}")
                    continue

                try:
                    messages = [
                        {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}
                    ]
                    text = self.processor.apply_chat_template(
                        messages,
                        add_generation_prompt=True,
                    )

                    request = {
                        "prompt": text,
                        "multi_modal_data": {"image": image}
                    }
                    requests.append(request)
                    valid_indices.append(idx)
                except Exception as e:
                    logger.error(f"Error preparing inference request for index {idx}: {e}")

            if not requests:
                return ["" for _ in prompts]

            num_workers = len(self.workers)
            distributed_requests = [
                requests[i::num_workers] for i in range(num_workers)
            ]

            temperature = self.config['model'].get('temperature', 1.0)
            sampling_params = SamplingParams(
                max_tokens=self.config['model']['max_tokens'],
                temperature=temperature
            )

            futures = [
                worker.run_inference.remote(reqs, sampling_params)
                for worker, reqs in zip(self.workers, distributed_requests)
            ]
            results = ray.get(futures)

            batch_results = ["" for _ in prompts]
            for worker_results, indices in zip(results, distributed_requests):
                for idx, result in zip(valid_indices, worker_results):
                    batch_results[idx] = result

            return batch_results
        except Exception as e:
            logger.error(f"Error in batch inference: {e}")
            raise

    def run(self):
        """Execute the full inference pipeline."""
        try:
            df = self._load_data()
            batch_size = self.config['model']['batch_size']
            all_results = []

            for batch_start in range(0, len(df), batch_size):
                batch_end = min(batch_start + batch_size, len(df))
                batch_df = df.iloc[batch_start:batch_end]

                logger.info(f"Processing batch {batch_start // batch_size + 1} (samples {batch_start}-{batch_end})")

                images, prompts, image_ids = self._load_data_batch(batch_df)
                media_dir = self.config['data']['media_dir']
                image_paths = [os.path.join(media_dir, str(img_id)) for img_id in image_ids]

                batch_responses = self._run_inference_batch(images, prompts, image_paths)
                batch_results = self._process_results(batch_responses, batch_df, image_ids)
                all_results.extend(batch_results)

            self._save_results(all_results)

            logger.info("Inference pipeline completed successfully")

        except Exception as e:
            logger.error(f"Error in inference pipeline: {e}")
            raise

    def _process_results(self, batch_responses: List[str], batch_df: pd.DataFrame, image_ids: List[str]) -> List[Dict[str, Any]]:
        """Process and structure inference results."""
        results = []

        for response, image_id in zip(batch_responses, image_ids):
            result = {
                'image_id': image_id,
                'raw_response': response,
                'error': ''
            }

            try:
                if response.strip():
                    parsed = self._parse_json_response(response)
                    result.update(parsed)
                else:
                    result['error'] = "Empty response from model"
            except Exception as e:
                result['error'] = str(e)

            results.append(result)

        return results

    def _save_results(self, results: List[Dict[str, Any]]):
        """Save results to output CSV file."""
        try:
            output_csv = self.config['output']['output_csv']
            include_raw = self.config['output']['include_raw_response']

            output_dir = os.path.dirname(output_csv)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)

            results_df = pd.DataFrame(results)

            cols = list(results_df.columns)
            ordered_cols = ['image_id', 'error']
            for col in cols:
                if col not in ordered_cols and col != 'raw_response':
                    ordered_cols.append(col)

            if include_raw:
                ordered_cols.append('raw_response')

            results_df = results_df[ordered_cols]
            results_df.to_csv(output_csv, index=False)
            logger.info(f"Results saved to {output_csv}")

            error_count = (results_df['error'] != '').sum()
            success_count = len(results_df) - error_count
            logger.info(f"Summary: {success_count} successful, {error_count} errors")

        except Exception as e:
            logger.error(f"Error saving results: {e}")
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Model inference pipeline using vLLM and Ray for distributed processing."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config_gemma3.yaml",
        help="Path to configuration YAML file (default: config_gemma3.yaml)"
    )
    args = parser.parse_args()

    try:
        inference = VLLMRayInference(config_path=args.config)
        inference.run()
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        exit(1)
