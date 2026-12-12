-- Схема базы данных веб-приложения (PostgreSQL).
-- Таблицы создаются автоматически при запуске (app/db.py, init_db); файл приведён для справки.

CREATE TABLE users (
	id SERIAL NOT NULL, 
	username VARCHAR(32) NOT NULL, 
	password_hash VARCHAR(256) NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	PRIMARY KEY (id)
);
CREATE UNIQUE INDEX ix_users_username ON users (username);

CREATE TABLE analyses (
	id SERIAL NOT NULL, 
	user_id INTEGER NOT NULL, 
	title VARCHAR(200) NOT NULL, 
	audio_name VARCHAR(255) NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	points INTEGER NOT NULL, 
	rmse_model FLOAT, 
	rmse_naive FLOAT, 
	skill_5s FLOAT, 
	result JSONB NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(user_id) REFERENCES users (id) ON DELETE CASCADE
);
CREATE INDEX ix_analyses_user_id ON analyses (user_id);
