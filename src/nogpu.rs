//! No graphics card on this system: the same names as gpu/card.rs, which nothing reaches.
use super::*;
#[derive(Clone, Copy, Default)]
pub struct Dev;
pub enum Card {}
pub fn lift(_: &mut W8) {}
#[allow(clippy::too_many_arguments)]
impl Card {
    pub fn new(_: &Model, _: usize, _: &mut Buf, _: usize) -> Option<Card> { None }
    pub fn forward(&mut self, _: &Pool, _: usize, _: &Model, _: &mut State, _: &Buf, _: usize, _: Want) { match *self {} }
    pub fn draft(&mut self, _: &Pool, _: usize, _: &Model, _: &State, _: &Buf, _: usize, _: &[u32], _: Option<&Seen>) -> (u32, f32) { match *self {} }
    pub fn commit(&mut self, _: &Model, _: &mut State, _: usize, _: usize) { match *self {} }
    pub fn times(&self) -> String { match *self {} }
    pub fn row(&self, _: usize, _: &mut [f32]) { match *self {} }
    pub fn set_row(&self, _: &[f32]) { match *self {} }
    pub fn save(&self, _: &State) -> Saved { match *self {} }
    pub fn load(&mut self, _: &mut State, _: &Saved, _: usize) { match *self {} }
    pub fn see(&mut self, _: &crate::vision::Tower, _: P<f32>, _: usize, _: &[f32]) -> Option<Vec<f32>> { match *self {} }
    pub fn clear(&mut self, _: &mut State) { match *self {} }
}
