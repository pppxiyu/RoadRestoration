"""Recorded information groups for refitted deletion."""
FAMILIES={
 'static_road':['normal_flow','capacity','free_flow_time','betweenness','endpoint_degree_min','endpoint_degree_max','detour_time_ratio','major','local','relevant_od_count','normal_od_time','normal_od_congestion'],
 'repair':['estimated_duration','estimated_severity'],
 'current_traffic':['current_flow','congestion_index','od_unreachable_fraction'],
 'local_history':['local_cumulative_unmet','local_cumulative_unmet_sd','local_previous_deviation','local_previous_deviation_sd','local_previous_reachable','previous_decision_congestion','previous_decision_congestion_missing'],
 'state_history':['day','completed_count','candidate_count','pending_estimated_work','global_external_ratio','global_cumulative_unmet','global_cumulative_unmet_sd','global_previous_deviation','global_previous_deviation_sd','global_previous_reachable','days_since_previous_decision'],
 'adjacent_roads':['adjacent_pending_count','adjacent_completed_fraction','adjacent_pending_flow','adjacent_pending_severity','adjacent_pending_work','adjacent_known_blocked_count'],
 'shared_paths':['shared_path_pending_count','shared_path_completed_count','shared_path_pending_work','shared_path_pending_severity','shared_path_known_blocked'],
 'competitors':['other_flow_mean','other_flow_max','other_flow_sd','other_duration_mean','other_duration_min','other_duration_max','other_duration_sd','other_severity_mean','other_severity_max','normal_flow_fraction_higher','duration_fraction_shorter']}
