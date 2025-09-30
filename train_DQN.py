import glob
import os
import sys
import random
import time
import cv2
import numpy as np
import math
import utility as ut
import model as md
import tensorflow as tf
from keras.models import load_model
import matplotlib.pyplot as plt
from keras import Sequential
from collections import deque
from keras.layers import Dense, Dropout, Conv2D, MaxPooling2D, Activation, Flatten
from keras.optimizers import Adam
import matplotlib.pyplot as plt
from keras.activations import relu, linear
from keras.callbacks import TensorBoard


np.random.seed(32)
random.seed(32)

try:
	sys.path.append(glob.glob('../../carla/dist/carla-*%d.%d-%s.egg' % (
		sys.version_info.major,
		sys.version_info.minor,
		'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0])
except IndexError:
	pass
import carla


IM_WIDTH = 640
IM_HEIGHT = 480
MODEL_NAME = '1X64X32X001_Hierarchical'
MIN_REPLAY_MEMORY_SIZE = 1_000
UPDATE_TARGET_EVERY = 4 
PREDICTION_BATCH_SIZE = 1
AGGREGATE_STATS_EVERY = 10

# Own Tensorboard class for logging
class ModifiedTensorBoard(TensorBoard):

	# Overriding init to set initial step and writer (we want one log file for all .fit() calls)
	def __init__(self, **kwargs):
		super().__init__(**kwargs)
		self.step = 1
		self.writer = tf.summary.create_file_writer(self.log_dir)

	# Overriding this method to stop creating default log writer
	def set_model(self, model):
		pass

	# Overrided, saves logs with our step number
	# (otherwise every .fit() will start writing from 0th step)
	def on_epoch_end(self, epoch, logs=None):
		self.update_stats(**logs)

	# Overrided
	# We train for one batch only, no need to save anything at epoch end
	def on_batch_end(self, batch, logs=None):
		pass

	# Overrided, so won't close writer
	def on_train_end(self, _):
		pass

	# Custom method for saving own metrics
	# Creates writer, writes custom metrics and closes writer
	def update_stats(self, **stats):
		self._write_logs(stats, self.step)

	def _write_logs(self, logs, index):
		with self.writer.as_default():
			for name, value in logs.items():
				tf.summary.scalar(name, value, step=index)
				self.step += 1
				self.writer.flush()


class DQN:

	""" input : discrete actions, state space, type of learning"""

	def __init__(self, action_space, state_space, type):

		self.action_space = action_space
		self.state_space = state_space
		self.epsilon = 0.8
		self.gamma = .99
		self.batch_size = 64
		self.epsilon_min = .01
		self.lr = 0.001
		self.epsilon_decay = .995
		self.memory = deque(maxlen=1000000)
		self.first_layer = 32
		self.second_layer = 16
		self.model = self.build_model()
		# Custom tensorboard object
		self.tensorboard = ModifiedTensorBoard(log_dir="logs/{}-{}".format(MODEL_NAME, int(time.time())))

		# Used to count when to update target network with main network's weights
		#self.target_update_counter = 0
		#self.graph = tf.get_default_graph()

		self.terminate = False
		self.last_logged_episode = 0
		self.training_initialized = False

		# Target model this is what we .predict against every step
		self.target_update_counter = 0
		self.target_model = self.build_model()
		self.target_model.set_weights(self.model.get_weights())
		self.type = type

	def build_model(self):

		model = Sequential()	
		model.add(Dense(self.first_layer, input_dim=self.state_space, activation=relu))
		model.add(Dense(self.second_layer, activation=relu))
		model.add(Dense(self.action_space, activation=linear))
		model.compile(loss="mse", optimizer=Adam(lr=self.lr), metrics=['accuracy'])
		return model

	def remember(self, state, action, reward, next_state, done):
		self.memory.append((state, action, reward, next_state, done))

	def act(self, state):

		if np.random.rand() <= self.epsilon:
			action = random.randrange(self.action_space)
			return action
		act_values = self.model.predict(state)
		print("act_values: ", act_values)
		print("act_values max: ", np.argmax(act_values[0]))
		return np.argmax(act_values[0])

	def replay(self,terminal_state,episode,ep_rewards):

		# Start training only if certain number of samples is already saved
		if len(self.memory) < self.batch_size:
			return

		# Get current states from minibatch, then query NN model for Q values
		minibatch = random.sample(self.memory, self.batch_size)

		states = np.array([i[0] for i in minibatch])
		actions = np.array([i[1] for i in minibatch])
		rewards = np.array([i[2] for i in minibatch])
		next_states = np.array([i[3] for i in minibatch])
		dones = np.array([i[4] for i in minibatch])

		states = np.squeeze(states)
		next_states = np.squeeze(next_states)

		targets = rewards + self.gamma*(np.amax(self.target_model.predict_on_batch(next_states), axis=1))*(1-dones)
		targets_full = self.model.predict_on_batch(states)
		ind = np.array([i for i in range(self.batch_size)])
		targets_full[[ind], [actions]] = targets

		

		self.model.fit(states, targets_full, batch_size=self.batch_size, epochs=1, verbose=0, shuffle=False)


		# Update target network counter every episode
		if terminal_state:
			self.target_update_counter += 1

		# If counter reaches set value, update target network with weights of main network
		if self.target_update_counter > UPDATE_TARGET_EVERY:
			self.target_model.set_weights(self.model.get_weights())
			self.target_update_counter = 0

		#Log in tensorboard
		if (not episode % AGGREGATE_STATS_EVERY or episode == 1) and (len(ep_rewards[-AGGREGATE_STATS_EVERY:])!=0):
				average_reward = sum(ep_rewards[-AGGREGATE_STATS_EVERY:])/len(ep_rewards[-AGGREGATE_STATS_EVERY:])
				min_reward = min(ep_rewards[-AGGREGATE_STATS_EVERY:])
				max_reward = max(ep_rewards[-AGGREGATE_STATS_EVERY:])
				self.tensorboard.update_stats(reward_avg=average_reward, reward_min=min_reward, reward_max=max_reward, epsilon=self.epsilon)


		if self.epsilon > self.epsilon_min:
			self.epsilon *= self.epsilon_decay

		#print(f'minibatch ----------{np.array([i[0] for i in minibatch])}')
		current_states = np.array([i[0] for i in minibatch])/255
		current_qs_list = self.model.predict(current_states, PREDICTION_BATCH_SIZE)

		# Get future states from minibatch, then query NN model for Q values
		# When using target network, query it, otherwise main network should be queried
		new_current_states = np.array([i[3] for i in minibatch])/255
		future_qs_list = self.target_model.predict(new_current_states, PREDICTION_BATCH_SIZE)

		X = []
		y = []

		#Now we need to enumerate our batches
		for index, (current_state, action, reward, new_current_state, done) in enumerate(minibatch):
			# If not a terminal state, get new q from future states, otherwise set it to 0
			# almost like with Q Learning, but we use just part of equation here
			if not done:
				max_future_q = np.max(future_qs_list[index])
				new_q = reward + self.gamma * max_future_q
			else:
				new_q = reward

			# Update Q value for given state
			current_qs = current_qs_list[index]
			current_qs[action] = new_q

			# And append to our training data
			X.append(current_state)
			y.append(current_qs)

		# Fit on all samples as one batch, log only on terminal state
		self.model.fit(np.array(X)/255, np.array(y), batch_size=self.batch_size, verbose=0, shuffle=False)

		# Update target network counter every episode
		if terminal_state:
			self.target_update_counter += 1

		# If counter reaches set value, update target network with weights of main network
		if self.target_update_counter > UPDATE_TARGET_EVERY:
			self.target_model.set_weights(self.model.get_weights())
			self.target_update_counter = 0

		if self.epsilon > self.epsilon_min:
			self.epsilon *= self.epsilon_decay

	def save_model(self):
		# serialize weights to HDF5
		self.model.save(str(self.type)+".h5")
		print("Saved model to disk")


def plot(loss):
	plt.plot([i+1 for i in range(0, len(loss), 2)], loss[::2])
	plt.show()


#Global Setting
SECONDS_PER_EPISODE = 60
SHOW_PREVIEW = False
IM_WIDTH = 640
IM_HEIGHT = 480


class CarlaVehicle(object):
	"""
	class responsable of:
		-spawning the ego vehicle
		-destroy the created objects
		-providing environment for RL training
	"""

	#Class Variables
	SHOW_CAM = SHOW_PREVIEW
	front_camera = None
	def __init__(self):
		self.client = carla.Client('127.0.0.1',2000)
		self.client.set_timeout(5.0)
		self.im_width = IM_WIDTH
		self.im_height = IM_HEIGHT

	def reset(self,Norender):
		'''reset function to reset the environment before 
		the begining of each episode
		:params Norender: to be set true during training
		'''
		self.collision_hist = []
		self.world = self.client.get_world()
		self.map = self.world.get_map()
		'''target_location: Orientation details of the target loacation
		(To be obtained from ro
		ute planner)'''
		#For right turn
		self.target_waypoint = carla.Transform(carla.Location(x = 1.89, y = 117.06, z=0), carla.Rotation(yaw=269.63))
		#For left turn
		#self.target_waypoint = carla.Transform(carla.Location(x = -72.7, y = 123.0, z=0), carla.Rotation(yaw=-88.33))

		#Code for setting no rendering mode
		if Norender:
			settings = self.world.get_settings()
			settings.no_rendering_mode = False
			self.world.apply_settings(settings)

		self.actor_list = []
		self.blueprint_library = self.world.get_blueprint_library()
		self.bp = self.blueprint_library.filter("vehicle.lincoln.mkz2017")[0]
		self.static_prop = self.blueprint_library.filter("static.prop.streetbarrier")[0]

		#create ego vehicle the reason for adding offset to z is to avoid collision
		#straight drive
		init_loc = carla.Location(x = 100, y = 130, z=2)
		self.target_loc_straight = carla.Location(x = 16.91, y = 130, z=0)
		#right turn
		#init_loc = carla.Location(x = 16.91, y = 130, z=2)
		#lane change
		#init_loc = carla.Location(x = 28.525513, y = 193.031601, z=2)
		init_pos = carla.Transform(init_loc, carla.Rotation(yaw=180))
		#left turn
		#init_loc = carla.Location(x = -86.759628, y = 137.367218, z=2)
		#left lane change
		#init_loc = carla.Location(x = 50.52, y = 135.91, z=1)
		#right lane change
		#init_loc = carla.Location(x=71.750694, y=131.111465, z=1)
		#==================For learning Lane Change Maneuver===============
		'''prop_1_loc = carla.Transform(carla.Location(x=69.970375, y=133.594208, z=0.014589), carla.Rotation(pitch=0.145088, yaw=-0.817204+90, roll=0.000000))
		prop_2_loc = carla.Transform(carla.Location(x=67.970741, y=133.622726, z=0.009964), carla.Rotation(pitch=0.119906, yaw=-0.817204+90, roll=0.000000))
		prop_3_loc = carla.Transform(carla.Location(x=83, y=130.111465, z=0.009964), carla.Rotation(pitch=0.119906, yaw=-0.817204+90, roll=0.000000))
		prop_1 = self.world.spawn_actor(self.static_prop, prop_1_loc)
		prop_2 = self.world.spawn_actor(self.static_prop, prop_2_loc)
		prop_3 = self.world.spawn_actor(self.static_prop, prop_3_loc)
		self.actor_list.append(prop_1)
		self.actor_list.append(prop_2)
		self.actor_list.append(prop_3)'''
		#init_pos = carla.Transform(init_loc, carla.Rotation(pitch=0.094270, yaw=-3.097657, roll=-1.246277))
		self.next_lane_target = self.map.get_waypoint(init_loc).get_left_lane()
		print(f'next_lane_target-----------{self.next_lane_target}')
		self.vehicle = self.world.spawn_actor(self.bp, init_pos)
		self.actor_list.append(self.vehicle)
		self.lane_id_ego = 0
		self.lane_id_target = 0
		self.yaw_vehicle = 0
		self.yaw_target_road =  0

		#Create location to spawn sensors
		transform = carla.Transform(carla.Location(x=2.5, z=0.7))

		#Create RGB front_camera
		'''self.rgb_cam = self.blueprint_library.find('sensor.camera.rgb')
		self.rgb_cam.set_attribute("image_size_x", f"{self.im_width}")
		self.rgb_cam.set_attribute("image_size_y", f"{self.im_height}")
		self.rgb_cam.set_attribute("fov", f"110")
		self.sensor = self.world.spawn_actor(self.rgb_cam, transform, attach_to=self.vehicle)
		self.actor_list.append(self.sensor)
		self.sensor.listen(lambda data: self.process_img(data))

		while self.front_camera is None:
			time.sleep(0.01)'''

		#Create Collision Sensors
		colsensor = self.blueprint_library.find("sensor.other.collision")
		self.colsensor = self.world.spawn_actor(colsensor, transform, attach_to=self.vehicle)
		self.actor_list.append(self.colsensor)
		self.colsensor.listen(lambda event: self.collision_data(event))
		self.episode_start = time.time()

	#record a collision event
	def collision_data(self, event):
		self.collision_hist.append(event)

	#Process Camera Image
	def process_img(self, image):
		i = np.array(image.raw_data)
		#print(i.shape)
		i2 = i.reshape((self.im_height, self.im_width, 4))
		i3 = i2[:, :, :3]
		if self.SHOW_CAM:
			cv2.imshow("", i3)
			cv2.waitKey(1)
		self.front_camera = i3

	
	def step(self, action):
		#Apply Vehicle Action
		self.vehicle.apply_control(carla.VehicleControl(throttle=action[0], steer=action[1], brake=action[2], reverse=action[3]))



	#Method taken by the DQN agent to learn the overall policy
	def step_overall(self,action):
		done = False
		self.vehicle.apply_control(carla.VehicleControl(throttle=action[0], steer=action[1], brake=action[2], reverse=action[3]))
		#Calculate vehicle speed
		kmh = self.get_speed()
		reward = 0
		location = self.get_location()
		sub_target_1  = carla.Transform(carla.Location(x = 16.91, y = 130, z=0))
		subtarget_2 = carla.Transform(carla.Location(x = 1.89, y = 117.06, z=0), carla.Rotation(yaw=269.63))
		target_yaw = self.target_waypoint.rotation.yaw
		target_location = self.target_waypoint.location
		vehicle_waypoint = self.map.get_waypoint(self.vehicle.get_location())
		current_location = vehicle_waypoint.transform.location
		current_yaw = vehicle_waypoint.transform.rotation.yaw

		#print(f'current location  {current_location} ------- current yaw ---- {current_yaw}')

		#Return difference of distance and angle
		norm_target, diff_angle = self.compute_magnitude_angle(target_location, current_location, target_yaw, current_yaw)

		#In case of collision terminate the episode
		if len(self.collision_hist) != 0:
			done = True
			print('collided')
			reward = reward-1000

		#If target is reached and the angle is achieved	
		if norm_target<=4.2 and diff_angle<=0.1:
			done = True
			print('target reached')
			reward = reward+100
		#Negative reward for steering before location
		reward = 1*(90-diff_angle)+1*(-norm_target)
		
		if kmh > 25 or kmh < 1:
			reward = reward-1
		if self.vehicle.is_at_traffic_light() and kmh<25:
			reward = reward+100
			

		if self.episode_start + SECONDS_PER_EPISODE < time.time():
			done = True

		return [kmh,norm_target,diff_angle] , reward, done, None





	def _get_obs(self):
		# State observation
		ego_trans = self.vehicle.get_transform()
		ego_x = ego_trans.location.x
		ego_y = ego_trans.location.y
		ego_yaw = ego_trans.rotation.yaw/180*np.pi
		lateral_dis, w = get_lane_dis(self.waypoints, ego_x, ego_y)
		delta_yaw = np.arcsin(np.cross(w, 
		np.array(np.array([np.cos(ego_yaw), np.sin(ego_yaw)]))))
		speed = get_speed()
		state = np.array([speed, lateral_dis, - delta_yaw])

	

	def get_vehicle(self):
		return self.vehicle

	def get_location(self):
		"""
			Get the position of a vehicle
			:param vehicle: the vehicle whose position is to get
			:return: speed as a float in Kmh
  		"""
		location = self.vehicle.get_location()
		return location

	def get_rotation(self):
		rotation = self.vehicle.get_transform().rotation
		return rotation


	def destroy(self):
		"""
			destroy all the actors
			:param self
			:return None
		"""
		print('destroying actors')
		for actor in self.actor_list:
			actor.destroy()
		print('done.')


	def get_speed(self):
		"""
			Compute speed of a vehicle in Kmh
			:param vehicle: the vehicle for which speed is calculated
			:return: speed as a float in Kmh
		"""
		vel = self.vehicle.get_velocity()
		return 3.6 * math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2)

	def get_info(self):
		"""
		Get the full info of a vehicle
		:param vehicle: the vehicle whose info is to get
		:return: a tuple of x, y positon, yaw angle and half length, width of the vehicle
		"""
		trans = self.vehicle.get_transform()
		x = trans.location.x
		y = trans.location.y
		yaw = trans.rotation.yaw / 180 * np.pi
		bb = vehicle.bounding_box
		l = bb.extent.x
		w = bb.extent.y
		info = (x, y, yaw, l, w)
		return info

	def get_lane_dis(self, waypoints, x, y, idx=2):
		"""
		Calculate distance from (x, y) to a certain waypoint
		:param waypoints: a list of list storing waypoints like [[x0, y0], [x1, y1], ...]
		:param x: x position of vehicle
		:param y: y position of vehicle
		:param idx: index of the waypoint to which the distance is calculated
		:return: a tuple of the distance and the waypoint orientation
		"""
		waypt = waypoints[idx]
		vec = np.array([x - waypt[0], y - waypt[1]])
		lv = np.linalg.norm(np.array(vec))
		w = np.array([np.cos(waypt[2]/180*np.pi), np.sin(waypt[2]/180*np.pi)])
		cross = np.cross(w, vec/lv)
		dis = - lv * cross
		return dis, w

	def compute_magnitude_angle(self, target_location, current_location, target_yaw, current_yaw):
		"""
		Compute relative angle and distance between a target_location and a current_location
		:param target_location: location of the target object
		:param current_location: location of the reference object
		:return: a tuple composed by the distance to the object and the angle between both objects
		"""
		target_vector = np.array([target_location.x - current_location.x, target_location.y - current_location.y])
		norm_target = np.linalg.norm(target_vector)
		current_yaw_rad = current_yaw % 360.0

		target_yaw_rad = target_yaw % 360.0
		diff = current_yaw_rad-target_yaw_rad
		print(diff)
		diff_angle = (abs((diff)) % 180.0)

		return (norm_target, diff_angle)

	def compute_magnitude(self, target_location, current_location):
		target_vector = np.array([target_location.x - current_location.x, target_location.y - current_location.y])
		norm_target = np.linalg.norm(target_vector)
		return norm_target


#overall action space
def choose_action_overall(choice):
	if choice==0:
		action = [0.5, 0, 0, False]
	elif choice==1:
		action = [0.6, 0, 0, False]
	elif choice==2:
		action = [0.5, 0.2, 0.0, False]
	elif choice==3:
		action = [0.5, 0.1, 0.0, False]
	else:
		action = [0.5, 1.0, 0.0, False]
	return action





# ==============================================================================
# -- Function trains DQN to achieve overall task ------------------------------
# -- Scenario Right turn on Traffic Jnction ------------------------------------
# ==============================================================================
def train_overall_dqn(episodes, agent):
	'''For comparison with RL agent 
	that learns the overall task'''
	#Create model
	loss = []
	overall_model = md.DQN(4,3,'Overall')
	for epi in range(episodes):
		try:
				#agent.reset(False)
				agent.reset(True)
				print(f'spawn suceeded----------')
				state = [0,50,0]
				state = np.reshape(state, (1,3))
				score = 0
				max_step = 100
				for i in range(max_step):
					choice = overall_model.act(state)
					action = choose_action_overall(choice)
					print(f"action ------------------> {action}")
					next_state, reward, done, _ = agent.step_overall(action)
					print(f'obs----------->{next_state}-----reward--- {reward} -----done--{done}')
					time.sleep(0.5)
					score += reward
					next_state = np.reshape(next_state, (1, 3))
					overall_model.remember(state, choice, reward, next_state, done)
					state = next_state
					overall_model.replay(done,epi,loss)
					if done:
						print("episode: {}/{}, score: {}".format(epi, episodes, score))
						break
				loss.append(score)
				# Average score of last 100 episode
				is_solved = 0
				if len(loss)>=100:
					is_solved = np.mean(loss[-100:])
				if is_solved > 500:
					print('\n Task Completed! \n')
					break
				print("Average over last 100 episode: {0:.2f} \n".format(is_solved))
		finally:
			overall_model.save_model()
			if agent != None:
				agent.destroy()
				time.sleep(5)
	return loss


# ==============================================================================
# -- NeuralNetworkControl ------------------------------------------------------
# -- Scenario Right turn on Traffic Jnction ------------------------------------
# -- Needs to be called from main ----------------------------------------------
# ==============================================================================
def nn_control():
	try:
		agent.reset(False)
		traffic_light = None
		straight_model = load_model('Straight_Model.h5')
		right_turn_model = load_model('Right_Turn_converged.h5')
		print(f'spawn suceeded----------')
		obs = [0,agent.get_location().x-19]
		while agent.get_location().x > 19:
			obs = np.reshape(obs, (1,2))
			choice = straight_model.predict(obs)
			action = choose_action_straight(np.argmax(choice[0]))
			obs, reward, done, _ = agent.step_straight(action)
			time.sleep(0.5)
			#Break if in traffic light trigger box
			if agent.get_vehicle().is_at_traffic_light():
				agent.step([0.0, 0.0, 1.0, False])
				#Stop at intersection
				traffic_light = agent.get_vehicle().get_traffic_light()
				break
		#Staye Stopped at traffic light
		agent.step([0.0, 0.0, 1.0, False])
		time.sleep(1)
		obs = [50,90]
		'''while(traffic_light.get_state() != carla.TrafficLightState.Green):
				print(traffic_light.get_state())'''
		done = False
		while(not done):
			obs = np.reshape(obs, (1,2))
			choice = right_turn_model.predict(obs)
			action = choose_action_rightturn(np.argmax(choice[0]))
			print(f'action-------------{action}')
			obs, reward, done, _ = agent.step_rightturn(action)
			print(f'obs----------->{obs}-----reward--- {reward} -----done--{done}')
			time.sleep(0.5)
		count = 0
		while count<10:
			print('Here')
			agent.step([0.5, 0.0, 0.0, False])
			time.sleep(0.5)
			count=count+1
		agent.step([0.0, 0.0, 1.0, False])
		time.sleep(5)
	finally:
		agent.destroy()
		time.sleep(5)

# ==============================================================================
# -- NeuralNetworkControl For Lane Change --------------------------------------
# -- Scenario Change Left Lane -------------------------------------------------
# -- Needs to be called from main ----------------------------------------------
# ==============================================================================
def nn_lane_change():
	try:
		agent.reset(False)
		left_lane_model = load_model('Left_LaneF.h5')
		print(f'spawn suceeded----------')
		next_state = [5,5,5,5]
		done = False
		while(not done):
			state = np.reshape(next_state, (1,4))
			choice = left_lane_model.predict(state)
			action = choose_action_leftlanechange(np.argmax(choice))
			print(f"action ------------------> {action}")
			next_state, reward, done, _ = agent.step_leftlanechange(action)
			time.sleep(0.1)
	finally:
		agent.destroy()
		time.sleep(5)


def nn_right_lane_change():
	try:
		agent.reset(False)
		right_lane_model = load_model('Right_Lane.h5')
		print(f'spawn suceeded----------')
		next_state = [5,5,5,5]
		done = False
		while(not done):
			state = np.reshape(next_state, (1,4))
			choice = right_lane_model.predict(state)
			action = choose_action_rightlanechange(np.argmax(choice))
			print(f"action ------------------> {action}")
			next_state, reward, done, _ = agent.step_rightlanechange(action)
			time.sleep(0.1)
	finally:
		agent.destroy()
		time.sleep(5)



if __name__ == '__main__':
	"""
	Main function
	"""
	agent = CarlaVehicle()
	#Code to train the models
	episodes = 15000
	# loss = train_hierarchical_dqn(episodes,agent)
	# plot(loss)
	# train_straight_DQN(episodes,agent)
	# train_overall_dqn(episodes,agent)  
	# train_hierarchical_dqn(episodes,agent) 
	# train_right_DQN(episodes,agent) 
	# train_left_DQN(episodes,agent)
	# train_left_lane_change(episodes,agent)
	# train_right_lane_change(episodes,agent) 

	# left_lane_model(episodes,agent)
	# left_lane

	

	#nn_lane_change()
	#Code for Manual Control
	#manual_control()
	#lane_control()
	#left_turn()
	#right_lane_control()
	#nn_right_lane_change()

