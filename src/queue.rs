use std::collections::{HashSet, VecDeque};
use std::time::Instant;

use teloxide::types::{ChatId, MessageId, UserId};
use tokio::sync::{Mutex, Notify};

pub struct Job {
    pub id: String,
    pub prompt: String,
    pub seconds: f64,
    pub seed: Option<u32>,
    pub as_wav: bool,
    pub chat_id: ChatId,
    pub user_id: UserId,
    pub reply_to: MessageId,
    pub ack_message: MessageId,
    #[allow(dead_code)]
    pub enqueued_at: Instant,
}

#[derive(Debug)]
pub enum EnqueueError {
    /// This user already has a request queued or running.
    UserBusy,
    /// The queue is at capacity.
    Full,
}

struct State {
    items: VecDeque<Job>,
    busy: bool,
    users: HashSet<UserId>,
}

pub struct Queue {
    capacity: usize,
    state: Mutex<State>,
    notify: Notify,
}

impl Queue {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            state: Mutex::new(State {
                items: VecDeque::new(),
                busy: false,
                users: HashSet::new(),
            }),
            notify: Notify::new(),
        }
    }

    /// Push a job if the user has none in flight and the queue has room.
    /// Returns the position (1 = currently generating, 2..n = queued behind).
    pub async fn try_push(&self, job: Job) -> Result<usize, EnqueueError> {
        let position = {
            let mut st = self.state.lock().await;
            if st.users.contains(&job.user_id) {
                return Err(EnqueueError::UserBusy);
            }
            if st.items.len() >= self.capacity {
                return Err(EnqueueError::Full);
            }
            let user_id = job.user_id;
            st.items.push_back(job);
            st.users.insert(user_id);
            st.items.len() + st.busy as usize
        };
        self.notify.notify_one();
        Ok(position)
    }

    /// Block until a job is available; marks the queue busy until `mark_done`.
    pub async fn pop(&self) -> Job {
        loop {
            {
                let mut st = self.state.lock().await;
                if let Some(job) = st.items.pop_front() {
                    st.busy = true;
                    return job;
                }
            }
            self.notify.notified().await;
        }
    }

    pub async fn mark_done(&self, user: UserId) {
        let mut st = self.state.lock().await;
        st.busy = false;
        st.users.remove(&user);
    }

    /// Current queue depth, for logging.
    #[allow(dead_code)]
    pub async fn pending(&self) -> usize {
        self.state.lock().await.items.len()
    }
}
