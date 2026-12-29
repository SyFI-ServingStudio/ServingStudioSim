//! Choosing a model: the `arch` selector of a deployment, one line per type, and the build. An arch's parameters are in `simulator/models/<name>/archs/<type>.rs`.
pub mod build;
pub mod config;
pub mod programs;

#[cfg(test)]
mod checkpoint_dtype_tests;
#[cfg(test)]
mod deployment_tests;
#[cfg(test)]
mod kv_layout_tests;
#[cfg(test)]
mod test_selector;
#[cfg(test)]
mod weight_crosscheck;
#[cfg(test)]
mod past_grid_tests;
#[cfg(test)]
mod work_map_tests;
