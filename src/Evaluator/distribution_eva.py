from collections import defaultdict

import numpy as np
import h3
from scipy.spatial.distance import jensenshannon, pdist, squareform
try:
    from ot import emd2
except ImportError:
    print("Warning: Could not import 'ot'. Wasserstein distance will not be available.")
    print("Please install it: pip install pot")
    emd2 = None

# h3_to_points_and_values 函数保持不变
def h3_to_points_and_values(h3_value_dict, ref_full_h3_list):
    points, values = [], []
    sorted_h3_indices = sorted(list(set(ref_full_h3_list)))
    if not sorted_h3_indices:
        return np.array([]).reshape(0, 2), np.array([])

    for h3_index_str in sorted_h3_indices:
        try:
            lat, lng = h3.cell_to_latlng(h3_index_str)
            points.append([lat, lng])
            values.append(max(0, float(h3_value_dict.get(h3_index_str, 0.0))))
        except Exception as e:
            print(f"Warning: Could not process H3 index {h3_index_str}. Skipping. Error: {e}")
            continue
    return np.array(points), np.array(values)


class DistributionEvaluator:
    """
    A class to evaluate the difference between two geographic distributions
    represented by H3 indices, using Jensen-Shannon (JS) divergence and
    Wasserstein distance.
    This version is robust to cases where one distribution is empty.
    """
    def __init__(self, predicted_h3_dict: dict, ground_truth_h3_dict: dict, all_h3_indices: list):
        if not all_h3_indices:
            raise ValueError("The list of all H3 indices cannot be empty.")
        if not (emd2 and jensenshannon and pdist and squareform):
             raise ImportError("Missing required libraries 'ot' or 'scipy'. Please install them.")

        self.predicted_dict = predicted_h3_dict
        self.ground_truth_dict = ground_truth_h3_dict
        self.all_h3_indices = all_h3_indices
        
        # Internal state for prepared data
        self.p_points, self.p_values = None, None
        self.q_points, self.q_values = None, None
        self.p_weights, self.q_weights = None, None
        self.cost_matrix = None

    def _prepare_data(self):
        """
        Processes the raw dictionaries into points and values.
        Normalization is now handled inside the evaluate method.
        """
        self.p_points, self.p_values = h3_to_points_and_values(self.predicted_dict, self.all_h3_indices)
        self.q_points, self.q_values = h3_to_points_and_values(self.ground_truth_dict, self.all_h3_indices)

        if not (self.p_points.shape[0] > 0 and np.array_equal(self.p_points, self.q_points)):
            print("Warning: Point sets are mismatched or empty. Evaluation will be skipped.")
            return False # <<< 修改：返回状态

        self.cost_matrix = squareform(pdist(self.p_points, metric='sqeuclidean'))
        if not np.all(np.isfinite(self.cost_matrix)):
            raise ValueError("Non-finite values found in the cost matrix.")
        return True # <<< 修改：返回状态

    def evaluate(self) -> dict:
        """
        Runs all evaluation metrics and returns the results.
        Handles edge cases where one or both distributions are empty.
        """
        if not self._prepare_data():
            return {'js_divergence': np.nan, 'wasserstein_distance': np.nan}

        p_sum = np.sum(self.p_values)
        q_sum = np.sum(self.q_values)

        # <<< 新增：处理核心边缘情况的逻辑
        # 情况1: 一个分布为空，另一个不为空 -> 最大差异
        is_p_empty = p_sum < 1e-9
        is_q_empty = q_sum < 1e-9
        
        if is_p_empty and not is_q_empty:
            return {'js_divergence': 1.0, 'wasserstein_distance': np.nan}
        if not is_p_empty and is_q_empty:
            return {'js_divergence': 1.0, 'wasserstein_distance': np.nan}

        # 情况2: 两个分布都为空 -> 没有差异
        if is_p_empty and is_q_empty:
            return {'js_divergence': 0.0, 'wasserstein_distance': 0.0}

        # <<< 修改：只有在两个分布都不为空时，才进行常规计算
        # 常规情况: 两个分布都不为空
        self.p_weights = self.p_values / p_sum
        self.q_weights = self.q_values / q_sum

        js_div = np.nan
        wass_dist = np.nan

        try:
            js_div = jensenshannon(self.p_weights, self.q_weights, base=2)
        except Exception as e:
            print(f"Error calculating JS divergence: {e}")

        try:
            # emd2 자체에서 이미 sum 체크를 하므로, 여기서는 바로 계산
            wass_dist = emd2(self.p_weights, self.q_weights, self.cost_matrix)
        except Exception as e:
            print(f"Error calculating Wasserstein distance: {e}")

        return {
            'js_divergence': js_div,
            'wasserstein_distance': wass_dist
        }

class HierarchicalDistributionEvaluator:
    """
    Performs a hierarchical evaluation by partitioning a large H3 area into
    smaller sub-regions and evaluating each one independently. This provides
    a more robust measure of similarity for sparse and uneven distributions.
    """
    def __init__(
        self,
        predicted_h3_dict: dict,
        ground_truth_h3_dict: dict,
        all_h3_indices: list,
        data_resolution: int,
        sub_region_resolution: int,
        aggregation_method: str = 'mean'
    ):
        """
        Initializes the hierarchical evaluator.

        Args:
            predicted_h3_dict (dict): Dictionary of predicted H3 values.
            ground_truth_h3_dict (dict): Dictionary of ground truth H3 values.
            all_h3_indices (list): A complete list of H3 indices at the data_resolution.
            data_resolution (int): The H3 resolution of the input data.
            sub_region_resolution (int): The coarser H3 resolution to define sub-regions.
                                         This must be a smaller number than data_resolution.
            aggregation_method (str): How to combine results from sub-regions.
                                      Can be 'mean' or 'sum'.
        """
        if not all_h3_indices:
            raise ValueError("The list of all H3 indices cannot be empty.")
        if sub_region_resolution >= data_resolution:
            raise ValueError(f"sub_region_resolution ({sub_region_resolution}) must be smaller (coarser) than data_resolution ({data_resolution}).")
        if aggregation_method not in ['mean', 'sum']:
            raise ValueError("aggregation_method must be either 'mean' or 'sum'.")

        self.predicted_dict = predicted_h3_dict
        self.ground_truth_dict = ground_truth_h3_dict
        self.all_h3_indices = all_h3_indices
        self.sub_region_resolution = sub_region_resolution
        self.aggregation_method = aggregation_method
        
        self.sub_regions = self._partition_space()
        print(f"Space partitioned into {len(self.sub_regions)} sub-regions using H3 resolution {self.sub_region_resolution}.")

    def _partition_space(self) -> dict:
        """
        Groups the fine-grained H3 indices by their parent cell at the
        coarser sub_region_resolution.

        Returns:
            dict: A dictionary mapping parent H3 indices to a list of
                  child H3 indices contained within them.
        """
        partitions = defaultdict(list)
        for h3_index in self.all_h3_indices:
            parent_h3 = h3.cell_to_parent(h3_index, self.sub_region_resolution)
            partitions[parent_h3].append(h3_index)
        return partitions

    def evaluate(self) -> dict:
        """
        Evaluates each sub-region and aggregates the results.

        Returns:
            dict: A dictionary containing the aggregated evaluation metrics
                  and the number of sub-regions that were successfully evaluated.
        """
        sub_region_js_results = []
        sub_region_wasserstein_results = []

        for parent_h3, child_h3_list in self.sub_regions.items():
            # Create local dictionaries for only the H3s in this sub-region
            local_pred_dict = {h: self.predicted_dict.get(h, 0.0) for h in child_h3_list}
            local_gt_dict = {h: self.ground_truth_dict.get(h, 0.0) for h in child_h3_list}

            # If a sub-region is completely empty in both prediction and ground truth,
            # its distance is 0. Skip full evaluation for efficiency.
            if not any(local_pred_dict.values()) and not any(local_gt_dict.values()):
                sub_region_js_results.append(0.0)
                sub_region_wasserstein_results.append(0.0)
                continue

            try:
                # Use the original evaluator for this sub-region
                evaluator = DistributionEvaluator(
                    predicted_h3_dict=local_pred_dict,
                    ground_truth_h3_dict=local_gt_dict,
                    all_h3_indices=child_h3_list
                )
                results = evaluator.evaluate()
                
                print(f"Evaluating sub-region {parent_h3}: JS={results['js_divergence']}, Wasserstein={results['wasserstein_distance']}")
                # Only include valid, non-NaN results in the final aggregation
                if not np.isnan(results['js_divergence']):
                    sub_region_js_results.append(results['js_divergence'])
                if not np.isnan(results['wasserstein_distance']):
                    sub_region_wasserstein_results.append(results['wasserstein_distance'])

            except (ImportError, ValueError, Exception) as e:
                # This allows the evaluation to continue even if one sub-region fails
                print(f"Warning: Could not evaluate sub-region {parent_h3}. Error: {e}")

        # Aggregate the results from all sub-regions
        if self.aggregation_method == 'mean':
            final_js = np.mean(sub_region_js_results) if sub_region_js_results else np.nan
            final_w = np.mean(sub_region_wasserstein_results) if sub_region_wasserstein_results else np.nan
        else: # 'sum'
            final_js = np.sum(sub_region_js_results)
            final_w = np.sum(sub_region_wasserstein_results)

        return {
            f'js_divergence_{self.aggregation_method}': final_js,
            f'wasserstein_distance_{self.aggregation_method}': final_w,
            'num_sub_regions_evaluated': len(sub_region_js_results)
        }
    

if __name__ == 'main':
    # --- 4. 评估 ---
    print("\n--- Performing Hierarchical Evaluation ---")

    # # Your data is at resolution 7 
    # DATA_RESOLUTION = 7 

    # # Define a range of sub-region resolutions to test.
    # # Remember, these must be smaller (coarser) than DATA_RESOLUTION.
    # resolutions_to_test = [6, 5, 4, 3] 

    # best_resolution = None
    # # Use a metric to decide "best", e.g., the one that shows the biggest
    # # difference between a baseline model and a better model.
    # # For now, we'll just store all results.
    # all_results = {}

    # for res in resolutions_to_test:
    #     print(f"\n--- Evaluating with sub-region resolution: {res} ---")
    #     try:
    #         hierarchical_evaluator = HierarchicalDistributionEvaluator(
    #             predicted_h3_dict=predicted_full_map_dict_baseline,
    #             ground_truth_h3_dict=ground_truth_full_h3_dict_generated,
    #             all_h3_indices=full_h3_list_generated,
    #             data_resolution=DATA_RESOLUTION,
    #             sub_region_resolution=res,
    #             aggregation_method='mean' # You can also test 'sum'
    #         )
            
    #         results = hierarchical_evaluator.evaluate()
    #         all_results[res] = results
            
    #         print(f"Results for res {res}:")
    #         print(f"  Aggregated JS Divergence: {results.get('js_divergence_mean')}")
    #         print(f"  Aggregated Wasserstein Distance: {results.get('wasserstein_distance_mean')}")
    #         print(f"  Sub-regions Evaluated: {results.get('num_sub_regions_evaluated')}")

    #     except (ValueError, Exception) as e:
    #         print(f"Could not evaluate at resolution {res}. Error: {e}")

    # # Now you can analyze 'all_results' to find the optimal sub-region size
    # # for your specific problem.
    # print("\n--- Summary of All Hierarchical Evaluations ---")
    # for res, metrics in all_results.items():
    #     print(f"Resolution {res}: JS Div = {metrics.get('js_divergence_mean'):.6f}, Wass Dist = {metrics.get('wasserstein_distance_mean'):.4f}")

    # # Your logging code would then save the results for the chosen resolution.